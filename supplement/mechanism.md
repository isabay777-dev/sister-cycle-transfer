# A post-result population calculation

The main simulation averages coefficients over small, separate movies. This diagnostic asks what happens in a single pooled population as the number of independent founders grows. It uses the original two fitted synthetic joint histograms. It provides neither a second training study nor an estimate of the distribution of finite sample coefficients.

## Observation law

At the 48 h cut write A for age since birth and X,Y for the two cycle lengths. In the independent simulation X and Y share the continuous CDF F and are independent of A because their own birth depends on earlier cycles. Let b be the uniform birth density on [0,16] and f the density of F. The expected density of births at t across generations 2 to 5 is

    b(t) + 2 (b*f)(t) + 4 (b*f*f)(t) + 8 (b*f*f*f)(t).

Here * denotes convolution. Restrict to 0 ≤ t ≤ 48, normalize and reflect at 48 to obtain the age law. This uses expected counts per founder because pooled pairs from many independent, finite trees are weighted by their multiplicity. The age distribution need not be uniform.

For complete cases let C be the event that both sisters have divided by the cut. The age law is tilted by P(C|A=a)=F(a)². Given age and C, the two durations are independent draws truncated above at a. For their common, marginal complete-case CDF G, Spearman correlation equals

    12 Var( E[G(X)|A,C] | C ).

This follows from conditional independence and the law of total covariance. The shared time left in the movie can therefore produce positive association in the observed pairs.

## Completion law

For an exchangeable completed pair U,V with common continuous CDF H, set R=H(U)−1/2 and S=H(V)−1/2. In the candidate population the coefficient equals

    12 Var( E[R|A] ) + 12 E[ Cov(R,S|A) ].

Each term uses the same pooled marginal transform. The within-age term is a covariance contribution on the pooled rank scale. It need not equal a mean of age-specific Spearman coefficients.

At age a, write W_i for the probability that a real duration is in bin i and at most a. Write L_i for the fraction of bin i above a and s=1−F(a). For joint bin probabilities J, the four contributions to the completed bin law are

    W_i W_j
    s W_i J_ij L_j / (J L)_i
    s W_j J_ji L_i / (J L)_j
    s² J_ij L_i L_j / (Lᵀ J L).

The four lines correspond to both observed, one observed in either direction and both unfinished. Terms of zero probability contribute zero. Each observed value retains its true density inside the observed part of its bin. Each imputed value is uniform on the surviving part. Integrate the resulting marginal over the age distribution first to obtain H. Then integrate conditional rank means and products to obtain the two covariance terms.

## Reproduction and checks

Run `python3 -B reproduce.py limit` from the root of the repository with NumPy, pandas and SciPy installed. This regenerates the four synthetic arrays from the original seeds and runs the grid and simulation checks in the fresh output directory. The arrays contain the two fitted joint distributions and their two fitted training marginals.

At a 0.005 h grid, the complete-case fraction is 0.33636 and the complete-case coefficient is 0.09522. Under dependent training the completed coefficient is 0.30352, partitioned into 0.00026 between ages and 0.30327 within ages. With independent training the completed coefficient is approximately 0.000003. Rounding the two components separately causes a one-unit difference in the last decimal. Changing the grid from 0.010 to 0.005 h changes the transfer coefficient by about 0.000027. These numerical comparisons do not give formal error bounds.

A separate simulation with 100 batches of 1,000 founders and one completion per batch yielded a complete-case coefficient of 0.09463 (MCSE 0.00231) and a completed coefficient of 0.30288 (MCSE 0.00132). The respective complete-case and completed populations have different age laws and rank transforms. Subtracting their components does not provide a causal decomposition.
