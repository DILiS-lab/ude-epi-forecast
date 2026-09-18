
git checkout -b add/pr-template
cat > .github/pull_request_template.md << 'EOF'

<!-- One-line summary of the change -->

## Type of Change

- [ ] Bugfix
- [ ] Feature / refactor
- [ ] Methodological decision
- [ ] Test coverage
- [ ] Documentation

## Motivation & Context

<!-- Why this change? What problem does it solve? -->

## For Methodological Changes

**Reasoning:**
**Impact:**

## Related Issues

<!-- Closes #..., Refs task-list item #... -->

## Limitations/ Follow-ups?

<!-- will there be extra work following from this  -->


## Testing

- [ ] All tests pass
- [ ] New tests added (if applicable)
- [ ] Smoke-tested on [preset name]

## Checklist

- [ ] Code follows project style (jax/equinox conventions)
- [ ] Docstrings updated
  EOF
  git add .github/pull_request_template.md
  git commit -m "docs: add pull request template"
  git push -u origin add/pr-template
