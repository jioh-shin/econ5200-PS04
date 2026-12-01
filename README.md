# Problem Set 4: Three Designs, One Question

## Objective
I examined whether participation in a job-placement programme increases workers' earnings using three different identification strategies.

## Methodology
- Simulated 30,000 workers, incorporating unobserved motivation, programme targeting, distance to the programme office, eligibility, and office-level shocks.
- Estimated programme effects using covariate adjustment, instrumental variables (IV), and fuzzy regression discontinuity (RD).
- Conducted sensitivity analysis and checked the identifying assumptions of each approach.
- Examined residuals, influential observations, and office-clustered standard errors.
- Implemented the three estimators in a Python module and tested them against known treatment effects.
- Constructed a specification curve across 33 alternative specifications.

## Key Findings
- The naive comparison was -11.158, despite a positive true treatment effect of 2.000.
- Covariate adjustment, IV, and fuzzy RD produced estimates of 3.333, 2.038, and 2.100, respectively.
- IV was selected as the preferred design, with an office-clustered 95% confidence interval of $1,472 to $2,604.
- Covariate selection had the largest impact on the adjustment model, while sample restriction had the largest impact on IV estimates.
- All 12 IV specifications produced positive estimates, ranging from 1.885 to 2.617.

I found that different identification strategies can produce substantially different estimates even when using the same data. Although IV showed relatively stable results across specifications, the credibility of its causal interpretation still depends on its identifying assumptions.
