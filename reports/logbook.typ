#align(center, text(17pt)[
  *Logbook for the `koopnet` experiments*
])
#grid(
  columns: (1fr),
  align(center)[
    Pietro Novelli \
    #link("mailto:pietronvll@gmail.com")
  ]
)
#let date(day, month, year) = {
    [*#day #month '#year* \ ]
}
#set math.equation(numbering: "(1)")
#show link: set text(blue)
#show link: underline


#date(2, "Feb", 23)
Some useful notes to implement the Koopman estimators.\
_*Reduced rank regression (primal)*_\
The reduced rank estimator in the primal formulation is $G_(gamma) := C_(gamma)^(-1/2) [|C_(gamma)^(-1/2)C_("XY")|]_r$. We now let $B:= C_(gamma)^(-1/2)C_("XY") = tilde(U)Sigma tilde(V)^(top)$, and
$ B B^(top) = C_(gamma)^(-1/2)C_("XY")C_("YX")C_(gamma)^(-1/2) = tilde(U)Sigma^(2) tilde(U)^(top). $
Now, we let $U := C_(gamma)^(-1/2)tilde(U)$, so that the eigenvalue equation above is equivalent to:
$ C_("XY")C_("YX")u_(i) = sigma_(i)^(2)C_(gamma)u_(i) $
where $u_(i)$ is the $i$-th column of $U$. Since $tilde(u)_(i)^(top)tilde(u)_(j) = delta_(i j)$, *it follows that the columns of* $U$ *should be normalized as* $u_(i)^(top)C_(gamma)u_(j) = delta_(i j)$. Finally, the following set of equalities $tilde(V)^(top) = Sigma^(-1)tilde(U)^(top)B = Sigma^(-1)U^(top)C_(gamma)^(1/2)B = Sigma^(-1)U^(top)C_("XY")$ yields immediately:
$ G_(gamma) = U U^(top)C_("XY"). $\
_*Spectral regularization (primal)*_\
Let $C_("X") = tilde(U)Lambda tilde(U)^(top)$ be the eigenvalue decomposition of $C_("X")$ and  $q:(0 , |C_("X")| ] arrow.r RR$ any spectral regularization scheme as defined in @Rosasco2005[Chapter 3]. By defining $U := tilde(U)sqrt(q(Lambda))$, one has
$ G_q = U U^(top)C_("XY"). $


#date(27, "Mar", 23)
Today I'll switch the logbook to _Typst_.\ Tested and added most of the batching utilities to the code, now working on the training loop. A list of missing functionalities so far:
+ A `train-test-validation` splitting method
+ A proper way to aggregate the node features after the forward pass
    + #link("https://jmlr.csail.mit.edu/papers/volume17/14-510/14-510.pdf")[ Distribution regression]
    + #link("https://arxiv.org/pdf/2202.03926.pdf")[Sliced Wasserstein distance] @Meunier2022[Algorithm 1 and Appendix D]
    + #link("https://arxiv.org/pdf/1903.11835.pdf")[Graph kernels]
+ A definition for the loss function.
In our setting we suppose that the GNN maps the set of nodes ${x_i in RR^d : i <= n}$ where $n$ is the number of atoms of the system into latent features ${h_i in RR^q : i <= n}$. The latent features define a discrete probability distribution $HH := sum_(i = 1)^n w_i delta_(h_i)$, where $w_i$ are possibly non-uniform weights. We now introduce two different ways to define a kernel on such objects.\
_*MMD kernels*_\
Let $k : RR^q times RR^q arrow.r RR$ be any PSD kernel on the latent space $RR^q$. The MMD feature map is given by
$ Phi_(k)^("MMD")(HH) := sum_(i=1)^n w_i k(dot.c, h_i). $ <MMD_feature_map>
The kernel element between two empirical distributions $HH := sum_(i = 1)^n w_i delta_(h_i)$ and $G := sum_(i = 1)^m s_i delta_(g_i)$ is therefore simply
$ angle.l Phi_(k)^("MMD")(HH), Phi_(k)^("MMD")(GG) angle.r = sum_(i = 1)^n sum_(j = 1)^m  w_i s_j k(h_i, g_j). $
A special case is given when the kernel $k(dot.c, h) = h$ is the _linear kernel_ and the weights $w_i = n^(-1) "for all" i$ are uniform. In such a case, $Phi_(k)^("MMD")(HH) = n^(-1) sum_(i = 1)^n h_i$ the MMD feature map is just given by the _mean_ of the latent node attributes.\
_*Sliced Wasserstein kenels*_
The _sliced Wasserstein_ distance corresponds to the usual Wasserstein distance over one-dimensional projections of the distribution centers. It is therefore appropriate to discuss the (closed-form) solutions of the OT problems for 1D empirical distributions $PP := sum_(i = 1)^n w_i delta_(x_i)$, where $x_i in RR "for all" i$. One has that
$ d_("W"_p)(PP, QQ):= norm(Phi^("SW"_p)(PP) - Phi^("SW"_p)(QQ))_("L"^(p)_((0,1))), $
where $Phi^("SW"_p)(PP)$ is the generalised inverse cumulative distribution function, and is the feature map associated with the sliced Wasserstein kernel. By defining as $x_((k))$ and $w_((k))$ the reordered centers and the corresponding weights, respectively, and defining $s_k := sum_(i = 1)^k w_((i))$ and $s_0 := 0$, one has
$ Phi^("SW"_p)(PP)(t) = {x_((k)) | s_(k-1) < t <= s_(k), k >= 1}. $
#date(28, "Mar", 23)
_*Sliced Wasserstein kenels, contd.*_\
For an empirical distribution supported over $RR^q$, the sliced Wasserstein distance is given by
$ d_("SW"_p)(PP, QQ):= integral  d_("W"_p)(theta^*_(\# PP), theta^*_(\# QQ)) d theta, $
where $d theta$ is the uniform measure over the sphere $SS^(q - 1)$ and $theta^*_(\# PP)$ is the one-dimensional push-forward measure for the linear functional $theta^* : RR^q arrow.r RR$ such that $x arrow.r.bar theta^*(x) = angle.l theta, x angle.r$. In practice, the sliced Wasserstein distance is approximated with an empirical average
$ d_("SW"_p)(PP, QQ) approx 1/J sum_(j = 1)^(J)  d_("W"_p)(theta^*_(j \# PP), theta^*_(j \# QQ)). $
#date(29, "Mar", 23)
Today's task is to check the code and try run a training loop. \
#date(30, "Mar", 23)
Yesterday I have corrected some bugs and implemented the MMD with linear kernel as baseline. Some problems so far:
+ Within `JAX` constraints and `jraph`'s interface is a bit hard to compile the `reVAMP` score. So for the moment everything is uncompiled. Possibly moving to `torch` could simplify stuff.
+ The training loop starts but:
  - I can handle only small batch sizes `batch_size = 128` at best.
  - The gradients shoot to `nan` randomly and break the loop.
  - The training stucks
  - Many hyperparameters to tune:
    + GNN architecture
    + `batch_size`
    + Cutoff radius for the graph. According to Luigi, a sensible interval is `cutoff` $in (2 angstrom, 5 angstrom)$
    + Lagtime
    + Von Neumann regularization strength for the `reVAMP` score.
#date(31, "Mar", 23)
Trying to use `SchNetPack` and `ASE` to streamlining the gnn training. I have succesfully implemented `SchNetPack` to train the GNN. There is a CPU bottleneck in computing the graph on the fly during training. Testing with only heavy atoms. The kernel matrices seem to be ill-conditioned, check that in the prototyping `ipynb`.\
#date(2, "Apr", 23)
A training run during the night was successful. Writing boilerplate code to load checkpoints, and feed the results into `kooplearn`. A set of features I would like to test to sell a possible paper are:
+ Mode visualization on graph nodes (with nice plots). That is, highlight the nodes (edges?) relevant during a transition (e.g. folding).
+ Control of the graph via Koopman
+ What about interpretability?
Implemented most of what I needed. The `gaussian MMD` kernel turns out to be a huge memory bottleneck. Possibly inducing training fails for large batch sizes. Trying to re-implement with a more memory-efficient strategy.\
#date(3, "Apr", 23)
Today trying to implement a memory efficient version of the Gaussian MMD, as well as switching the codebase from `schnetpack` to `pytorch-geometric`. After some though, probably is fine to stay with `schnetpack`, as `pytorch-geometric` does not have anything to deal with periodic boundary conditions.\
#date(4, "Apr", 23)
The memory efficient computation of the Gaussian MMD is still an open problem. With Vladi today we clarified that the reVAMP score is appropriate also in our kernelized case. Specifically, in
$ "reVAMP"(theta; rho) := frac(norm(K_"XY"(theta))_("HS")^2,norm(K_"X"(theta))norm(K_"Y"(theta))) - rho D_("vN")(K_"X"(theta), "Id") - rho D_("vN")(K_"Y"(theta), "Id") $
the first term is responsible for the alignment between the learned RKHS and the original $L^2(cal(X), pi)$, while the second and third regularization terms are responsible for reducing the metric distortion. \
#date(6, "Apr", 23)
I was finally able to implement the custom cuda Kernel for the gaussian kernel mean embedding. Still missing the backward pass, which I'll however implement in pure `python`. \
#date(7, "Apr", 23)
I wrote that I can implement the backward pass in pure `python`, which is however impossible without wasting crazy amounts of mem. Doing a `CUDA` extension for the backward pass as well. \
#date(11, "Apr", 23)
Short Easter break. Starting back today. \
#date(12, "Apr", 23)
Notes on implementing the forward and backward passes of the kernel mean embedding algorithm within a custom made `CUDA` kernel. I have the input $X "of shape" (T, n_x, d)$ and output $X "of shape" (T', n_y, d)$. The kernel mean embedding is a matrix $(T, T')$ whose elements are
$ K_(t t') := 1/(n_x n_y)sum_(n n') k(x_(t n), y_(t' n')). $
Its jacobian is given by
$ (diff K_(t t')) / (diff x_(theta nu)) = delta_(t theta)/(n_x n_y) sum_(n') nabla_x k(x_(theta nu), y_(t' n')) $
The `vjp` rule with an output gradient $G$ of shape $(T, T')$ is therefore
$ macron(X)_(theta nu) := 1/(n_x n_y) sum_(t' n') nabla_x k(x_(theta nu), y_(t' n'))G_(theta t'). $
Setting up the `CUDA` code I would like to have 1 thread for each of the elements of $macron(X)_(theta nu)$, which has shape $(T, n_x, d)$. My idea is to load tiles of $Y$ and $G$ into the shared memory and iterate.
The expression for the Gaussian kernel reads 
$ macron(X)_(theta nu i) := -1/(n_x n_y sigma^2) sum_(t')G_(theta t') sum_(n') (x_(theta nu i ) - y_(t' n' i)) product_(j = 1)^d k(x_(theta nu j ), y_(t' n' j)). $ \ 
#date(13, "Apr", 23)
I decided to refrain from implementing the backward pass in `CUDA` and move on. For the kernel learning project I will just use the linear KME, while for the transfer learning project the forward pass is sufficient. \
#date(21, "Apr", 23)
Back from sickness, I have implemented the neighbour-list caching for marginally faster training speeds. Still hoping to train a good representation for learning the Koopman operator. \
#date(25, "Apr", 23)
A bit stuck, trying to analyse the trained representation for Chignolin, and get something out of it. Some preliminary results: both PCR and RRR estimate the slowest transition on a timescale of $lt.tilde 1 "ns"$, while according to the original analysis is on the order of $40 "ns"$ (see table S1 of the supporting material of _How Fast-Folding Proteins Fold_). Re-running the simulation with `lagtime = 20` corresponding to $Delta t approx 4 "ns"$. \ \
Another note: I am approaching the calculation of the descriptors inefficiently. I should capitalize on the work done with the state interpreter paper. \
#date(26, "Apr", 23)
I am analysing the results of the simulations, but it seems I am not even able to distinguish between open/closed states. I am trying to not use any reduced rank estimator. \
#date(27, "Apr", 23)
The results on the graph NN works beautifully. Need to load the checkpoints online as a backup. Adding an example to compare the classical `VAMP` score with ours. \
#date(28, "Apr", 23)
This morning I have implemented the `VAMP` vs. `reVAMP` for the simple square root model considered in the library `deeptime`. The classical VAMP score eventually fails and does not train, while our reVAMP is much more stable. Side note: I would like to start using `JAX` again, maybe on the next experiment. Also, I need to refactor sliglhtly the codebase. \
#date(4, "May", 23)
Haven't wrote for some days, but kept working. Summary of main edits in the past days: 
+ Added a continuous-time version for the GNN experiment. Running a training loop now, monitoring from wandb. The loss is not going down noticeably, possibly I need to tune the $Delta t$ to promote numerical stability.
+ Adding now an example for traffic forecasting. \
#date(8, "May", 23)
Not updating the report consistently, but working nonetheless. Debugged and optimized the training loop for the "traffic example", I will now work on trying to find out what is failing (numerically) for the continuous GNN example.


#bibliography("bibliography.bib")