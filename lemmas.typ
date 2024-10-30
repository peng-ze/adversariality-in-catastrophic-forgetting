#import "local.typ": *

= Lemmas

== Weighted Fourth-Order Moments

Putting the inner product in the expected square, we will encounter the high-order (up to 4) moments of Gaussian random matrices, for which we extend the #link("https://en.wikipedia.org/wiki/Isserlis%27_theorem")[Isserlis' theorem]
#lemma("Isserlis's Theorem")[
  If $vec(X) := (X_1, dots, X_4)$ is a zero-mean multivariate normal random vector (possibly degenerated), then
  $
    ex(X_1 X_2 X_3 X_4) = ex(X_1 X_2) ex(X_3 X_4) + ex(X_1 X_3) ex(X_2 X_4) + ex(X_1 X_4) ex(X_2 X_3).
  $
]
in the following lemmas:
#lemma[
  If $X$ are Gaussian random matrices whose elements have variance $sigma^2$, and $A$ is a suitably sized matrix, then
  $
    ex(X A X^top)
    =&  sigma^2 trace(A) I.
  $
]<lemma:second_moment>
#lemma[
  If $X$ are Gaussian random matrices whose elements have variance $sigma^2$, and $A, B$ are suitably sized matrices, then
  $
    ex(X A X^top B X)
    =&  0.
  $
]<lemma:third_moment>
#lemma[
  If $X$ are Gaussian random matrices whose elements have variance $sigma^2$, and $A, B, C, D$ are suitably sized matrices, then
  $
    ex(X A X^top B X C X^top)
    =&  sigma^4 (trace(A) trace(C) B + trace(A^top C) B^top + trace(A C) trace(B) I)
  $
]<lemma:forth_moment>
#proof[
  $
    ex(X A C^top B X C X^top)_(i, s)
    =&  ex(sum_(j, k, l) sum_(p,q,r) X_(i, j) A_(j, k) (X^top)_(k, l) B_(l, p) X_(p, q) C_(q, r) (X^top)_(r, s))\
    =&  sum_(j, k, l) sum_(p,q,r) ex( X_(i, j) A_(j, k) X_(l, k) B_(l, p) X_(p, q) C_(q, r) X_(s, r))\
    =&  sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(l, k) X_(p, q) X_(s, r))\
    #hint[Isserlis's Theorem]
    =&    sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(l, k)) dot ex(X_(p, q) X_(s, r))\
      &+  sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(p, q)) dot ex(X_(l, k) X_(s, r))\
      &+  sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(s, r)) dot ex(X_(l, k) X_(p, q) )\
  $
  For the first term to be non-zero, we have $i=l, j=k, p=s, q=r$ and 
  $ 
    sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(l, k)) dot ex(X_(p, q) X_(s, r))
    =&  sigma^4 sum_(j) sum_(q) A_(j, j) B_(i, s) C_(q, q)
    =&  sigma^4 trace(A) trace(C) B_(i, s).
  $
  Similarly, for the second term, we have $i=p, j=q, l=s, k=r$ and
  $
    sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(p, q)) dot ex(X_(l, k) X_(s, r))
    =&  sigma^4 sum_(j, k) A_(j, k) B_(s, i) C_(j, k)
    =&  sigma^4 trace(A^top C) (B^top)_(i, s)
  $
  For the third term, we have $i=s, j=r, l=p, k=q$ and
  $
    sum_(j, k, l) sum_(p,q,r) A_(j, k) B_(l, p) C_(q, r) dot ex( X_(i, j) X_(s, r)) dot ex(X_(l, k) X_(p, q) )
    =& sigma^2 dot II[i=s] dot sum_(j, k, l) A_(j, k) B_(l, l) C_(k, j) = sigma^2 trace(A C) trace(B) I_(i, s).
  $
  Summing up, we have
  $
    ex(X A X^top B X C X^top)_(i, s)
    =&  sigma^4 (trace(A) trace(C) B + trace(A^top C) B^top + trace(A C) trace(B) I).
  $
]