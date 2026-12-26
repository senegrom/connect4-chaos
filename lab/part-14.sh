# The largest policy alone on the machine, in every form.
for way in 'as is' learn slow slower fresh; do
  if [ "$way" != 'as is' ]; then git checkout -q scripts/perfect-classic-policy.mjs; node lab/patch.mjs $way .; node lab/patch.mjs hook; fi
  echo "ORDER $way"; timed node lab/split.mjs 7x6:2 js 22
done
echo 'PAGE'; timed node lab/split.mjs 7x6:2 page 16
