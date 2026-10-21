# DEC support-prioritized reweighting protocol

This is an exploratory, hypothesis-driven rerun intended to test whether the full
DEC formulation can recover the high compatibility of Support-only while retaining
non-zero sufficiency and contradiction constraints.

The candidate is fixed before its new validation runs:

- total DEC loss weight: 0.40;
- support/sufficiency/contradiction weights: 0.65/0.20/0.15;
- compatibility margin: 0.25;
- three seeds: 260830, 260831, and 260832;
- doctor feedback disabled during training;
- same historical train/validation split and common warm start as the registered
  DEC mechanism comparison;
- validation-only training first; no test prediction export during this stage.

The candidate may proceed to a frozen historical-test evaluation only if its
three-seed validation Macro-F1 is no more than 0.5 percentage points below the
registered default Full DEC and either compatibility accuracy or target margin
improves. The output must be retained even if this gate fails.

Because previous historical-test results have already informed this hypothesis,
any later test result is exploratory and cannot be described as untouched final
confirmation. A genuinely confirmatory claim requires a newly locked external or
prospective cohort.
