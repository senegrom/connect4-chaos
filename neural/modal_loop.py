"""Modal training loop driver (stage 2: actors AND learner on H100s).

Keeps K `selfplay_gpu` calls in flight with the newest checkpoint in
models/ on the Volume, and one `learn` call training the next generation
from that checkpoint over the exact shards plus the newest replay window.
The Volume is the record: every shard and checkpoint lives there and the
learner reads it there; `modal volume get connect4-tables models/<name>`
fetches one. <root> is C4_NEURAL_ROOT (default
E:/tmp-claude/connect4-tools/neural) and is created if missing.
Stop with <root>/modal-loop.stop (in-flight calls are collected first).
Log: <root>/modal-loop.log, which also says why a driver stopped.

The journal, <root>/modal-loop.calls.json, is the run: the generation and
checkpoint it has reached, the fresh positions counted, and every call in
flight. A start that names that generation and checkpoint resumes it. One
that names another is refused, so an old command line cannot silently start
again from an old checkpoint; remove the file to start a new run.

A call is given up only on Modal's answer: a terminal failure, or "no result
yet" past CEILING_SECONDS, when it is cancelled. Anything else a poll raises
is this client failing to reach Modal and says nothing about the call, which
is polled again. A role failing C4_MAX_FAILURES times in a row, or the
workspace's spend limit, drains the loop like a stop request.

Usage: python -m neural.modal_loop <init model name on Volume> <first gen> [K=3]
       [games=4096] [steps=6000] [batch=1024] [lr=4e-4] [window=4000000]
       [min_new_positions=2000000] [sims] [arena_every] [arena_lag] [shapes]
       [target_sims] [target_share] [entropy_bonus=0] [q_seed=1] [replay_fraction=0.75]
       [policy_target=visits|gumbel] [root_value_weight=0] [exact_subdir=datasets-v3]
       [until_gen=0] [action_value_weight=0]
"""
import json
import os
from neural.training_config import (ARENA_GAMES, ARENA_SEED, ARENA_SHAPES, ARENA_SIMS, DEFAULT_SIMS,
                                    FUNCTION_TIMEOUT_HOURS, parse_shape_spec, validate_selfplay)
import re
import threading
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("C4_NEURAL_ROOT", "E:/tmp-claude/connect4-tools/neural"))
LOG = ROOT / "modal-loop.log"
STOP = ROOT / "modal-loop.stop"
# Every call spawned and not yet collected, rewritten whenever that set
# changes: a driver that crashes or is killed leaves the IDs behind, and the
# next start reattaches to them instead of paying for a second set.
JOURNAL = ROOT / "modal-loop.calls.json"
ROOT.mkdir(parents=True, exist_ok=True)
OUT_SUBDIR = "replay-gpu"
ROLES = ("actor", "learner", "arena")
# A call with no result this long after its spawn is cancelled and released
# as a failure: two attempts at its function's timeout (FUNCTION_TIMEOUT_HOURS,
# which modal_app.py's functions take as theirs: actors and arenas 2 h, the
# learner 3 h) - Modal restarts a preempted input with a fresh timeout - plus
# two hours of queueing. A poll cannot always tell a failed call from a
# running one, and a slot held for ever is never replaced, while a stop
# request waits for it.
CEILING_SECONDS = {role: (2 * hours + 2) * 3600 for role, hours in FUNCTION_TIMEOUT_HOURS.items()}


def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def argument(position, name, read=str, default=None):
    """The command line's argument at `position` (see Usage above), read as
    `read` - str, int or float - or `default` where the command line ends
    before it; the two without a default are required. A value that cannot
    be read is refused under the argument's name: int() alone quotes only
    the text, which on a command line shifted by one is another setting's."""
    if len(sys.argv) <= position:
        if default is None:
            raise ValueError(f"argument {position} ({name}) is missing: python -m neural.modal_loop "
                             "<init model name on Volume> <first gen> [...]")
        return default
    try:
        return read(sys.argv[position])
    except ValueError:
        raise ValueError(f"argument {position} ({name}) must be {'an integer' if read is int else 'a number'}, "
                         f"not {sys.argv[position]!r}") from None


def environment_integer(name, default):
    """An integer setting of the environment, refused by the variable's name
    when it is not one."""
    value = os.environ.get(name, str(default))
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{name} must be an integer, not {value!r}") from None


def read_settings():
    """This run's settings, from the command line and the environment, as the
    module's globals. main() reads them, where the module used to as it
    loaded: one that does not parse then reaches the log like every other
    refusal to start."""
    global INIT_MODEL, GEN, K, GAMES, STEPS, BATCH, LR, WINDOW, MIN_NEW, SIMS, ARENA_EVERY, ARENA_LAG
    global SHAPES, TARGET_SIMS, TARGET_SHARE, ENTROPY_BONUS, Q_SEED, REPLAY_FRACTION, POLICY_TARGET
    global ROOT_VALUE_WEIGHT, EXACT_SUBDIR, UNTIL_GEN, GZIP_LEVEL, HOLDOUT_CONFIGS, MAX_FAILURES
    global ACTION_VALUE_WEIGHT
    # More arguments than the usage lists are one value that arrived as two:
    # Windows PowerShell's Start-Process quotes nothing, so a -Shapes with a
    # space in it shifted every argument after it by one. The launcher quotes
    # such a value now; a command line written by hand may not.
    if len(sys.argv) > 24:
        raise ValueError(f"{len(sys.argv) - 1} arguments, and the driver takes 23 at most: a value with a "
                         "space in it arrives as two unless it is quoted")
    INIT_MODEL = argument(1, "init model")
    GEN = argument(2, "first gen", int)
    K = argument(3, "K", int, 3)
    GAMES = argument(4, "games", int, 4096)
    STEPS = argument(5, "steps", int, 6000)
    BATCH = argument(6, "batch", int, 1024)
    LR = argument(7, "lr", float, 4e-4)
    WINDOW = argument(8, "window", int, 4_000_000)
    # Pacing: a generation starts only after MIN_NEW fresh self-play positions
    # arrived since the previous one was spawned (a run's first is exempt), so
    # the learner re-sees each position about (steps*batch*0.75)/MIN_NEW times
    # instead of spinning on stale data; idle learner time is unbilled. The
    # journal keeps the count, so a restart that carries on where the driver
    # stopped is not a run's first (see resumes_pacing).
    MIN_NEW = argument(9, "min_new_positions", int, 2_000_000)
    # Every actor uses PUCT; the removed two-ply mode is not a valid budget.
    SIMS = argument(10, "sims", int, DEFAULT_SIMS)
    # Every ARENA_EVERY generations the newest model plays the ancestor
    # ARENA_LAG successful learner steps behind it, across every playable board.
    # Explicit lineage, not all files in models/, defines those predecessors.
    ARENA_EVERY = argument(11, "arena_every", int, 5)
    ARENA_LAG = argument(12, "arena_lag", int, 5)
    # "all" includes every UI-supported board and the narrower training boards,
    # with Connect 3 through 5 in both rule sets. The heads are size-agnostic.
    SHAPES = argument(13, "shapes", default="all")
    # Deep targets on a share of plies (0 keeps every ply at SIMS).
    TARGET_SIMS = argument(14, "target_sims", int, 0)
    TARGET_SHARE = argument(15, "target_share", float, 0.25)
    # Weight of the learner's policy-entropy bonus (DISTILL_ENTROPY_BONUS); 0 = off.
    ENTROPY_BONUS = argument(16, "entropy_bonus", float, 0.0)
    # 0 = the actors' searches start unvisited children from zero instead of the
    # Q head's expected value (MCTS_Q_SEED); fewer deep-search blunders measured.
    # Anything but 0 or 1 is rejected before the first spawn.
    Q_SEED = {"1": True, "0": False}.get(argument(17, "q_seed", default="1"))
    # Share of each learner batch drawn from replay (the rest from the exact tables).
    REPLAY_FRACTION = argument(18, "replay_fraction", float, 0.75)
    # "visits" (deep plies' visit counts) or "gumbel" (improved policy on every ply).
    POLICY_TARGET = argument(19, "policy_target", default="visits")
    # Weight of the search-value term in the learner's value loss (0 = off).
    ROOT_VALUE_WEIGHT = argument(20, "root_value_weight", float, 0.0)
    # The exact-table corpus on the Volume; docs/NEURAL_CHAOS.md records how
    # datasets-v3 was built. The learner fails when it is missing or empty.
    EXACT_SUBDIR = argument(21, "exact_subdir", default="datasets-v3")
    # The last generation to train; 0 trains until the stop file appears. Once
    # that generation is published nothing more is paid for: no learner, no
    # self-play, and the actors still running are cancelled, since no learner
    # will ever read their shards. Its arena, when one is due, still plays.
    UNTIL_GEN = argument(22, "until_gen", int, 0)
    # Weight of the search's value of each move in the learner's Q loss (0 =
    # off: only the solved boards teach the Q head).
    ACTION_VALUE_WEIGHT = argument(23, "action_value_weight", float, 0.0)
    # Read here and passed to the remote functions as arguments: a container does
    # not inherit this environment, so setting them only here used to do nothing.
    GZIP_LEVEL = environment_integer("C4_REPLAY_GZIP_LEVEL", 1)
    HOLDOUT_CONFIGS = os.environ.get("DISTILL_HOLDOUT_CONFIGS", "")
    # Consecutive failures of one role that stop all submission (see above).
    MAX_FAILURES = environment_integer("C4_MAX_FAILURES", 3)


def connect():
    """Import Modal and name the deployed functions and the Volume. main()
    does it, for the reason it reads the settings: an interpreter without
    the modal package - C4_MODAL_PYTHON naming another environment, say -
    ended the driver as the module loaded, with nothing in the log."""
    global modal, actor_fn, learn_fn, arena_fn, vol
    import modal
    actor_fn = modal.Function.from_name("connect4-chaos", "selfplay_gpu")
    learn_fn = modal.Function.from_name("connect4-chaos", "learn")
    arena_fn = modal.Function.from_name("connect4-chaos", "arena")
    vol = modal.Volume.from_name("connect4-tables")


# A dropped connection says nothing about the job on the other side: the
# call keeps running and will finish. Only a real error means the work is
# gone, so polling distinguishes the two and keeps waiting through outages.
TRANSIENT = ("connectionerror", "getaddrinfo", "connection lost", "connection reset",
             "streamterminated", "broken pipe", "unavailable", "deadline",
             "timed out", "temporarily unavailable", "eof occurred")


def is_transient(exc):
    """Whether an exception from a poll or a spawn leaves the call as it was.

    get(timeout=0) raises Python's TimeoutError when no output is ready. The
    terminal SDK exceptions below describe a completed failure or an output
    that cannot be retrieved: polling the same call will never recover it,
    so it is retired through the normal failure path (and never replaced
    after shutdown is requested), whatever transport words its message holds.

    Remote failures come back as results (modal_app.failures_returned), so
    what else a poll raises is this client failing to reach Modal: a gRPC
    status (ServiceError, InternalError - often with an empty message), a
    rate limit, or a connection that did not survive the SDK's own retries.
    None of them says anything about the call, which keeps running, and
    CEILING_SECONDS bounds how long it is waited for. Classes are looked up
    by name, for compatibility across Modal SDK versions.
    """
    exceptions = getattr(modal, "exception", None)

    def classes(*names):
        return tuple(cls for name in names if isinstance(cls := getattr(exceptions, name, None), type))

    if isinstance(exc, classes("FunctionTimeoutError", "OutputExpiredError", "RemoteError",
                               "ExecutionError", "InternalFailure", "DeserializationError")):
        return False
    if isinstance(exc, (OSError,) + classes("ServiceError", "InternalError", "ResourceExhaustedError",
                                            "ConnectionError")):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in TRANSIENT)


def with_timeout(seconds, work, *args):
    """Runs `work` on a helper thread and gives up after `seconds`.

    A Volume read that never returns froze the driver for three hours: it
    raised nothing, so the retry logic never saw a failure and the loop
    simply stopped. Every network call the loop depends on now has a
    deadline.
    """
    result = {}

    def run():
        try:
            result["value"] = work(*args)
        except BaseException as exc:                     # noqa: BLE001
            result["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError(f"{getattr(work, '__name__', 'call')} exceeded {seconds}s")
    if "error" in result:
        raise result["error"]
    return result.get("value")


def published_history():
    """Restore only INIT_MODEL's successful ancestry from immutable sidecars.

    Legacy checkpoints are roots: missing provenance is never reconstructed
    from filenames, experiments or failed-but-retained checkpoints. A read
    failure disables old-history arenas but does not stop new training.
    Only the newest ARENA_LAG + 1 are read: no arena looks further back, and
    walking a long ancestry under one deadline could only fail it.
    """
    from neural.checkpoint_lineage import read_history

    try:
        history = with_timeout(60, read_history, vol.read_file, INIT_MODEL, ARENA_LAG + 1)
    except Exception as exc:
        log(f"could not read checkpoint lineage: {type(exc).__name__}: {str(exc)[:120]}; "
            "arena history starts at the initial checkpoint")
        return [INIT_MODEL]
    log(f"restored {len(history)} checkpoints in the initial model's lineage")
    return history


def not_found_errors():
    """What a Volume listing raises for a missing path, across SDK versions."""
    return (FileNotFoundError,) + tuple(
        cls for cls in (getattr(getattr(modal, "exception", None), "NotFoundError", None),)
        if isinstance(cls, type))


def require_initial_model():
    """Fail before the first spawn when models/<INIT_MODEL> is not on the
    Volume. Otherwise K actors and a learner each start a container, fail
    minutes later, and count towards the failure cap on the way."""
    try:
        entries = with_timeout(60, vol.listdir, f"models/{INIT_MODEL}")
    except not_found_errors():
        entries = []
    if not any(Path(str(entry.path)).name == INIT_MODEL for entry in entries):
        raise FileNotFoundError(f"models/{INIT_MODEL} is not on the Volume; upload it first with "
                                f"`modal volume put connect4-tables <file> models/{INIT_MODEL}`")


def require_next_generation():
    """GEN must follow the initial model's generation when its lineage gives
    one. A wrong GEN publishes lineage whose generations do not increase, and
    read_history then refuses the whole chain, so it never has an arena or a
    prune again. An imported checkpoint has no record and sets no constraint;
    a record that cannot be read leaves GEN unchecked, as it leaves the
    arena history empty."""
    from neural.checkpoint_lineage import read_generation

    try:
        parent = with_timeout(60, read_generation, vol.read_file, INIT_MODEL)
    except Exception as exc:
        log(f"could not read the lineage of {INIT_MODEL}: {type(exc).__name__}: {str(exc)[:120]}; "
            "the first generation is not checked against it")
        return
    if parent is not None and GEN != parent + 1:
        raise ValueError(f"{INIT_MODEL} is generation {parent} by its lineage, so the first "
                         f"generation is {parent + 1}, not {GEN}")


def training_data():
    """Fail before the first spawn when EXACT_SUBDIR holds no exact training
    shards, and return how many replay shards OUT_SUBDIR holds.

    Without this, a missing corpus surfaced when the first learner failed,
    with K actors already started beside it. `--task dataset` and `prepare`
    write to datasets/ unless given --out-subdir; the learner reads EXACT_SUBDIR.
    """
    def names(directory):
        try:
            return [Path(str(entry.path)).name for entry in with_timeout(120, vol.listdir, directory)]
        except not_found_errors():
            return []

    # Shard 0000 of each board is held out; training rows come from the rest.
    training = [name for name in names(EXACT_SUBDIR)
                if re.search(r"-\d{4}\.pt$", name) and not name.endswith("-0000.pt")]
    if not training:
        raise FileNotFoundError(
            f"{EXACT_SUBDIR}/ on the Volume holds no exact training shards (<board>-0001.pt and on); "
            "build the corpus first (docs/NEURAL_CHAOS.md), with --out-subdir on dataset and prepare")
    replay = sum(name.endswith(".pt.gz") for name in names(OUT_SUBDIR))
    log(f"exact corpus {EXACT_SUBDIR}/: {len(training)} training shards; {OUT_SUBDIR}/: {replay} replay shards")
    return replay


def terminal(exc):
    """Whether what a poll raised is Modal's answer that no result will come.
    Remote failures come back as results (modal_app.failures_returned), so
    every other error is this client's, and the call runs on."""
    exceptions = getattr(modal, "exception", None)
    names = ("FunctionTimeoutError", "OutputExpiredError", "RemoteError", "ExecutionError", "InternalFailure",
             "DeserializationError", "NotFoundError")
    return isinstance(exc, tuple(cls for name in names if isinstance(cls := getattr(exceptions, name, None), type)))


def write_journal(run, calls):
    """Record the run and its calls in flight, atomically (see JOURNAL)."""
    record = {"version": 2, "run": run, "calls": [{"id": cid, **{k: v for k, v in call.items() if k != "call"}}
                                                    for cid, call in calls.items()]}
    temporary = JOURNAL.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    temporary.replace(JOURNAL)


def restore_journal():
    """(run, calls) of the journal when this start names its generation and
    checkpoint, with its calls reattached; (None, {}) without a journal."""
    try:
        record = json.loads(JOURNAL.read_text(encoding="utf-8"))
        run, calls = record["run"], {entry.pop("id"): entry for entry in record["calls"]}
        reached, positions = (run["gen"], run["model"]), run["positions"]
        if (record["version"] != 2 or type(run["prefilling"]) is not bool
                or not (positions is None or type(positions) is int and positions >= 0)
                or any(call["role"] not in ROLES or not isinstance(call["spawned"], (int, float))
                       or call["role"] == "learner" and type(call["gen"]) is not int for call in calls.values())):
            raise ValueError("unknown format")
    except FileNotFoundError:
        return None, {}
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{JOURNAL} is not a readable call journal ({type(exc).__name__}); check the "
                         "Modal dashboard for calls still running, then remove it") from exc
    if reached != (GEN, INIT_MODEL):
        raise ValueError(f"{JOURNAL} holds a run at gen {reached[0]} from {reached[1]} with {len(calls)} calls in "
                         f"flight, not gen {GEN} from {INIT_MODEL}: start with -Init {reached[1]} -Gen {reached[0]} "
                         "to resume it, or remove the file to start another run")
    for cid, call in calls.items():
        call.update(call=modal.FunctionCall.from_id(cid), restored=True)
        log(f"{call['role']} {cid} reattached from {JOURNAL.name}")
    return run, calls


def discard_retained(name):
    """Delete the checkpoint and optimizer state that a failed learner left
    without lineage. The generation is retrained, so nothing will load them,
    and every failure would otherwise leave both on the Volume."""
    if not name.endswith(".pt") or "/" in name or "\\" in name:
        log(f"not removing {name!r}: not a checkpoint name")
        return []
    removed = []
    for path in (f"models/{name}", f"models/{name}.opt"):
        try:
            with_timeout(60, vol.remove_file, path)
            removed.append(path)
        except FileNotFoundError:
            continue
        except Exception as exc:
            log(f"could not remove {path}: {type(exc).__name__}: {str(exc)[:120]}; neural.prune can")
    return removed


def main():
    """Runs the loop, and logs why it stopped when a refusal to start or an
    error ended it. Raised alone, the reason reached only stderr, which the
    launcher sends to a file the next launch overwrites, after it had already
    printed the driver's pid: modal-loop.log still ended with the last run's
    "loop end". The settings are read and Modal is imported here for the
    same reason: as the module loaded, an argument that was not a number - a
    value with a space in it had shifted the rest by one - a bad
    C4_MAX_FAILURES or an interpreter without the modal package ended the
    driver before this function was called."""
    try:
        read_settings()
        connect()
        drive()
    except BaseException as exc:
        log(f"driver stopped: {type(exc).__name__}" + (f": {exc}" if str(exc) else ""))
        raise


def drive():
    validate_selfplay(GAMES, SIMS, SHAPES, TARGET_SIMS, TARGET_SHARE)
    if K < 1 or STEPS < 1 or BATCH < 1 or WINDOW < 1 or MIN_NEW < 0:
        raise ValueError("Actor count, steps, batch and window must be positive; pacing nonnegative")
    if ARENA_EVERY < 0 or ARENA_LAG < 1 or not (0 < LR < float("inf")):
        raise ValueError("Invalid arena schedule or learning rate")
    # Everything the remote functions would reject, rejected here: a bad
    # value used to cost a container start per spawn, and a retry forever.
    if GEN < 0 or MAX_FAILURES < 1:
        raise ValueError("The first generation must be nonnegative and C4_MAX_FAILURES positive")
    if not INIT_MODEL.endswith(".pt") or "/" in INIT_MODEL or "\\" in INIT_MODEL:
        raise ValueError(f"the initial model must be a .pt file name under models/, not {INIT_MODEL!r}")
    if POLICY_TARGET not in ("visits", "gumbel"):
        raise ValueError(f"policy_target must be 'visits' or 'gumbel', not {POLICY_TARGET!r}")
    if Q_SEED is None:
        raise ValueError("q_seed must be 0 or 1")
    if not 0 <= REPLAY_FRACTION <= 1:
        raise ValueError("replay_fraction must be between 0 and 1")
    if not all(0 <= weight < float("inf") for weight in (ENTROPY_BONUS, ROOT_VALUE_WEIGHT, ACTION_VALUE_WEIGHT)):
        raise ValueError("entropy_bonus, root_value_weight and action_value_weight must be finite and nonnegative")
    if not EXACT_SUBDIR.strip("/ ") or ".." in EXACT_SUBDIR.split("/"):
        raise ValueError(f"exact_subdir must name a directory under the Volume, not {EXACT_SUBDIR!r}")
    if UNTIL_GEN and UNTIL_GEN < GEN:
        raise ValueError(f"until_gen {UNTIL_GEN} comes before the first generation {GEN}")
    if UNTIL_GEN < 0:
        raise ValueError("until_gen must be 0 (no limit) or a generation number")
    if not 0 <= GZIP_LEVEL <= 9:
        raise ValueError("C4_REPLAY_GZIP_LEVEL must be between 0 and 9")
    for tag in HOLDOUT_CONFIGS.split(","):
        if tag.strip() and parse_shape_spec(tag) is None:
            raise ValueError("DISTILL_HOLDOUT_CONFIGS must name specific configurations, not 'all'")
    require_initial_model()
    require_next_generation()
    replay_shards = training_data()
    model, gen = INIT_MODEL, GEN
    seed_base = (int(time.time()) % 10_000_000) * 100
    # Calls in flight by id, as the journal keeps them, each with its Modal
    # handle under `call`; `restored` marks a previous driver's.
    run, calls = restore_journal()
    published = published_history()   # so a restart does not delay the next arena
    spawned = finished = 0
    # None = no pacing: a new run's first generation, or a failed learner's
    # retry. An empty replay window holds the first learner back until the
    # actors have written a whole one: without replay it trains on the exact
    # rows alone, and on a partial window for many epochs.
    prefilling = run["prefilling"] if run else REPLAY_FRACTION > 0 and replay_shards == 0
    new_positions = run["positions"] if run else 0 if prefilling else None
    required = WINDOW if prefilling else MIN_NEW
    if new_positions is None:
        log(f"{'resumed' if run else 'new run'}: the next learner waits for no fresh positions")
    else:
        log(f"{'resumed' if run else 'new run'}: {new_positions} of {required} fresh positions "
            + ("for a whole replay window" if prefilling else "since the last learner's spawn"))
    waiting_logged = False
    failures = dict.fromkeys(ROLES, 0)
    log(f"loop start init={model} gen={gen} K={K} games={GAMES} steps={STEPS} batch={BATCH} "
        f"lr={LR} entropy={ENTROPY_BONUS} window={WINDOW} minNew={MIN_NEW} sims={SIMS} "
        f"targetSims={TARGET_SIMS} targetShare={TARGET_SHARE} qseed={int(Q_SEED)} "
        f"replay={REPLAY_FRACTION} target={POLICY_TARGET} rootValue={ROOT_VALUE_WEIGHT} actionValue={ACTION_VALUE_WEIGHT} "
        f"exact={EXACT_SUBDIR} holdouts={HOLDOUT_CONFIGS or '-'} gzip={GZIP_LEVEL} "
        f"maxFailures={MAX_FAILURES} untilGen={UNTIL_GEN or '-'} seedBase={seed_base}")
    stopping = False
    journaled = None
    ended_logged = False

    def trained_enough():
        # `gen` is the next generation to train; past UNTIL_GEN the run is done.
        return bool(UNTIL_GEN) and gen > UNTIL_GEN

    def stop_requested():
        # Network calls can outlive the loop's initial check.
        # Recheck at each submission boundary; once observed, drain only.
        nonlocal stopping
        stopping = stopping or STOP.exists()
        return stopping

    def failed(role, restored=False):
        # MAX_FAILURES in a row in one role stop all submission, like a stop
        # request: what is in flight drains, nothing new is paid for.
        nonlocal stopping
        if restored:
            return
        failures[role] += 1
        if failures[role] >= MAX_FAILURES and not stopping:
            stopping = True
            log(f"{role} failed {failures[role]} times in a row: submitting nothing more and "
                f"draining the calls in flight (C4_MAX_FAILURES={MAX_FAILURES})")

    def record():
        # Journal the run whenever it changes. A journal that cannot be
        # written now - a reader or a scanner holds it - is written next pass.
        nonlocal journaled
        state = (gen, model, new_positions, prefilling, tuple(calls))
        if state != journaled:
            try:
                write_journal(dict(gen=gen, model=model, positions=new_positions, prefilling=prefilling), calls)
                journaled = state
            except OSError as exc:
                log(f"could not write {JOURNAL.name}: {type(exc).__name__}: {str(exc)[:160]}; tried again next pass")

    def running(role):
        return [cid for cid, call in calls.items() if call["role"] == role]

    def submit(role, function, *args, _detail, **options):
        """Spawn a call and journal it; None when it did not go through."""
        nonlocal stopping
        try:
            call = function.spawn(*args, **options)
        except Exception as exc:
            log(f"{role} spawn failed: {type(exc).__name__}: {str(exc)[:200]}")
            if "spend limit" in str(exc).lower():
                stopping = True
                log("the workspace's spend limit is reached: submitting nothing more and draining the calls in flight")
            elif not is_transient(exc):
                failed(role)
            return None
        calls[call.object_id] = dict(role=role, spawned=time.time(), restored=False, call=call, **_detail)
        return call.object_id

    def poll(cid):
        """(done, result) of a call: a result that is None is a failure, logged here."""
        call = calls[cid]
        role, age = call["role"], time.time() - call["spawned"]
        try:
            return True, call["call"].get(timeout=0)
        except TimeoutError:                    # Modal's answer: no result yet
            if age <= CEILING_SECONDS[role]:
                return False, None
            log(f"{role} {cid}: no result {age / 3600:.1f} h after its spawn, past its function's timeout; cancelled")
            try:
                with_timeout(60, call["call"].cancel)
            except Exception as exc:            # Modal's own timeout still bounds it
                log(f"{role} {cid}: cancel failed ({type(exc).__name__}: {str(exc)[:120]})")
        except Exception as exc:
            if not terminal(exc) and age <= 2 * CEILING_SECONDS[role]:
                log(f"{role} {cid}: {type(exc).__name__} while polling; still tracked")
                return False, None
            log(f"{role} {cid} failed: {type(exc).__name__}: {str(exc)[:200]}")
        return True, None

    try:
        record()
        while True:
            # What is in flight is read before anything is submitted: a restart
            # may find a learner due and actors that finished meanwhile, whose
            # positions count towards that learner, which trains on them.
            for cid in running("actor"):
                done, result = poll(cid)
                if not done:
                    continue
                restored = calls.pop(cid)["restored"]
                if result is None:
                    failed("actor", restored)
                elif result.get("exit") == 0 and result.get("shard"):
                    failures["actor"] = 0
                    finished += 1
                    match = re.search(r"games, (\d+) positions", result.get("out") or "")
                    if match and new_positions is not None:
                        new_positions += int(match.group(1))
                    summary = (result.get("out") or "").strip().splitlines()
                    log(f"actor {cid} done {result['seconds']}s on {result.get('gpu')} -> Volume {OUT_SUBDIR}/"
                        f"{result['shard']} ({(result.get('shard_bytes') or 0) / 1e6:.1f} MB gz) {summary[-1] if summary else ''}")
                else:
                    log(f"actor {cid} exit={result.get('exit')} err={(result.get('err') or '')[-300:]!r}")
                    failed("actor", restored)
                    time.sleep(30)
            for lcid in running("learner"):
                done, result = poll(lcid)
                if done:
                    entry = calls.pop(lcid)
                    lgen, restored = entry["gen"], entry["restored"]
                    # A run whose evaluation alone failed has saved everything
                    # and written its lineage: its checkpoint is used as usual.
                    result = result or {}
                    adopted = bool(result.get("adopted"))
                    if result.get("model") and (result.get("exit") == 0 or adopted):
                        failures["learner"] = 0
                        model = result["model"]
                        gen = lgen + 1
                        published.append(model)
                        if (ARENA_EVERY and not running("arena") and len(published) > ARENA_LAG
                                and lgen % ARENA_EVERY == 0 and not stop_requested()):
                            older = published[-1 - ARENA_LAG]
                            cid = submit("arena", arena_fn, model, older, ARENA_GAMES, ARENA_SIMS, ARENA_SHAPES,
                                         ARENA_SEED, _detail=dict(newer=model, older=older))
                            if cid:
                                record()
                                log(f"arena spawned {cid}: {model} vs {older}")
                        if adopted:
                            log(f"learner gen {lgen}: evaluation failed after training finished; adopted "
                                f"models/{model} with lineage. err={(result.get('err') or '')[-300:]!r}")
                        log(f"learner gen {lgen} done {result['seconds']}s on {result.get('gpu')} "
                            f"(staging {result.get('staging_seconds')}s, replay {result.get('replay_positions')} "
                            f"positions / {result.get('replay_shards')} shards, optimizer "
                            f"{'saved' if result.get('optimizer_state') else 'fresh'}) -> models/{model}")
                        skipped, excluded = result.get("skipped_shards"), result.get("excluded_shards")
                        errors = result.get("replay_errors") or []
                        if skipped or excluded or errors:
                            log(f"  gen {lgen} replay staging skipped {skipped} unreadable and excluded "
                                f"{excluded} ineligible shards" + (f": {'; '.join(errors)}" if errors else ""))
                        for line in result.get("lines", []):
                            log(f"  gen {lgen} {line}")
                    else:
                        # What a failed run retained has no lineage and is
                        # retrained; the next attempt must not leave another.
                        retained = ""
                        if result.get("model"):
                            removed = discard_retained(result["model"])
                            retained = (f"; removed the retained {' and '.join(removed)}" if removed
                                        else f"; models/{result['model']} is still on the Volume")
                        log(f"learner gen {lgen} exit={result.get('exit')} err={(result.get('err') or '')[-400:]!r}; "
                            f"retry in 120 s{retained}")
                        new_positions = None       # as above: the retry is not paced again
                        failed("learner", restored)
                        time.sleep(120)
            for acid in running("arena"):
                done, report = poll(acid)
                if done:
                    restored = calls.pop(acid)["restored"]
                    if report is not None and report.get("exit") == 0:
                        failures["arena"] = 0
                        for line in (report.get("out") or "").strip().splitlines():
                            log(f"  {line.strip()}")
                    else:
                        if report is not None:
                            log(f"arena exit={report.get('exit')} {(report.get('err') or '')[-200:]!r}")
                        failed("arena", restored)
            if trained_enough() and not ended_logged:
                ended_logged = True
                for cid in running("actor"):
                    try:
                        with_timeout(60, calls[cid]["call"].cancel)
                    except Exception as exc:
                        # Still running, so still polled and journaled until
                        # it finishes or reaches its ceiling.
                        log(f"actor {cid}: cancel failed ({type(exc).__name__}: {str(exc)[:120]}); still tracked")
                        continue
                    del calls[cid]
                record()
                log(f"generation {UNTIL_GEN} published: training done, "
                    f"{'waiting for its arena' if running('arena') else 'nothing left to wait for'}")
            if not stop_requested() and not trained_enough():
                ready = new_positions is None or new_positions >= required
                if not running("learner") and not ready and not waiting_logged:
                    log(f"learner pacing: {new_positions} of {required} fresh positions "
                        + ("for the first replay window" if prefilling else f"since gen {gen - 1}"))
                    waiting_logged = True
                if not running("learner") and ready and not stop_requested():
                    cid = submit("learner", learn_fn, gen, model, STEPS, BATCH, LR, REPLAY_FRACTION, WINDOW,
                                 exact_subdir=EXACT_SUBDIR, entropy_bonus=ENTROPY_BONUS,
                                 root_value_weight=ROOT_VALUE_WEIGHT, holdout_configs=HOLDOUT_CONFIGS,
                                 action_value_weight=ACTION_VALUE_WEIGHT,
                                 _detail=dict(gen=gen, init=model))
                    if cid is None:
                        time.sleep(60)
                    else:
                        counted, new_positions, required, prefilling = new_positions, 0, MIN_NEW, False
                        record()
                        log(f"learner spawned {cid} gen={gen} init={model} (fresh positions since last spawn: {counted})")
                        waiting_logged = False
                while len(running("actor")) < K and not stop_requested():
                    spawned += 1
                    seed = seed_base + spawned
                    cid = submit("actor", actor_fn, model, GAMES, SHAPES, seed, OUT_SUBDIR, SIMS, TARGET_SIMS,
                                 TARGET_SHARE, q_seed=Q_SEED, policy_target=POLICY_TARGET, gzip_level=GZIP_LEVEL,
                                 _detail=dict(seed=seed, model=model))
                    if cid is None:
                        time.sleep(60)
                        break
                    record()
                    log(f"actor spawned {cid} seed={seed} model={model}")
            record()
            if (stop_requested() or trained_enough()) and not calls:
                break
            time.sleep(10)
    finally:
        # However the loop ends, the journal lists what is still running, so
        # the next start can reattach to it rather than pay for it twice.
        record()
        if calls:
            log(f"driver exiting with {len(calls)} calls in flight; {JOURNAL} lists them for the next start")
    log(f"loop end: actors spawned {spawned}, finished {finished}, next gen {gen}, model {model}")


if __name__ == "__main__":
    main()
