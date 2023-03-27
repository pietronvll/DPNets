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
#show link: set text(blue)
#show link: underline


#date(27, "Mar", 23) Today I'll switch the logbook to _Typst_.\ Tested and added most of the batching utilities to the code, now working on the training loop. A list of missing functionalities so far:
+ A `train-test-validation` splitting method
+ A proper way to aggregate the node features after the forward pass
    + #link("https://jmlr.csail.mit.edu/papers/volume17/14-510/14-510.pdf")[ kernel distribution regression/kernel mean embedding] [Eq. 9]
    + #link("https://arxiv.org/pdf/1903.11835.pdf")[graph kernels]
+ A definition for the loss function