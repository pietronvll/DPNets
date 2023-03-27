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


#date(27, "Mar", 23) Today I'll switch the logbook to _Typst_.\ Tested and added most of the batching utilities to the code, now working on the training loop. A list of missing functionalities so far:
+ A `train-test-validation` splitting method
+ A proper way to aggregate the node features after the forward pass
    + #link("https://jmlr.csail.mit.edu/papers/volume17/14-510/14-510.pdf")[ Distribution regression]
    + #link("https://arxiv.org/pdf/2202.03926.pdf")[Sliced Wasserstein distance] (Algorithm 1 and Appendix D)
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
