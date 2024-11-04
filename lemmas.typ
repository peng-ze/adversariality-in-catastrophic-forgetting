#import "local.typ": *

= Lemmas

== Weighted Fourth-Order Moments

Putting the inner product in the expected square, we will encounter the high-order (up to 4) moments of Gaussian random matrices, for which we extend the #link("https://en.wikipedia.org/wiki/Isserlis%27_theorem")[Isserlis' theorem]
#lemma("Isserlis's Theorem")[
  If $vec(X) := (X_1, dots, X_4)$ is a zero-mean multivariate normal random vector (possibly degenerated), then
  $
    ex(X_1 X_2 X_3 X_4) = ex(X_1 X_2) ex(X_3 X_4) + ex(X_1 X_3) ex(X_2 X_4) + ex(X_1 X_4) ex(X_2 X_3).
  $
]<lemma:Isserlis>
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

== Kronecker-Mixed Forth-Order Moments

#lemma[
  Assume $input ~ cal(N)(0, I)$, then
  $
    ex(input input^top kronecker input input^top)
    =&  ex((input kronecker input) (input kronecker input)^top)
    =&  vectorize(I) vectorize(I)^top + I_(dim^2 input) + (vec(1)^top kronecker I kronecker vec(1)) hadamard (vec(1)^top kronecker I kronecker vec(1))^top
  $
]
#proof[
  $
    &ex(input input^top kronecker input input^top)_(i j, k l) = ex((input kronecker input) (input kronecker input)^top)_(i j, k l)
    =  ex(x_i x_j x_k x_l)\
    #hint[@lemma:Isserlis]
    =&  ex(x_i x_j) ex(x_k x_l)
        + ex(x_i x_k) ex(x_j x_l)
        + ex(x_i x_l) ex(x_j x_k),
  $
  where by $i j$ we mean $(i-1) dot dim input + j$.
  Among them,
  $
        [ex(x_i x_j) ex(x_k x_l)]_(i j, k l)
    =&  [I_(i, j) dot I_(k, l)]_(i j, k l)
    =&  vectorize(I) vectorize(I)^top,
  $
  $
        [ex(x_i x_k) ex(x_j x_l)]_(i j, k l)
    =&  [ex(x_i x_k)]_(i, k) hadamard [ex(x_j x_l)]_(j,l)
    =&  ex(input input^top) kronecker ex(input input^top) = I kronecker I = I_(dim^2 input),
  $
  and 
  $
      [ex(x_i x_l) ex(x_j x_k)]_(i j, k l)
      =&  [ex(x_i x_l)]_(i j, k l) hadamard [ex(x_j x_k)]_(i j, k l)\
      =&   (underbrace(vec(1)^top kronecker, #text[replicating along $l$]) (ex(input input^top) underbrace(kronecker vec(1), #text[replicating along $i$]))) hadamard ( vec(1) kronecker (ex(input input^top) kronecker vec(1)^top))\
      =&  (vec(1)^top kronecker I kronecker vec(1)) hadamard (vec(1) kronecker I kronecker vec(1)^top)\
      =&  (vec(1)^top kronecker I kronecker vec(1)) hadamard (vec(1)^top kronecker I kronecker vec(1))^top
  $
  To sum up,
  $
    ex(input input^top kronecker input input^top)= vectorize(I) vectorize(I)^top + I_(dim^2 input) + (vec(1)^top kronecker I kronecker vec(1)) hadamard (vec(1)^top kronecker I kronecker vec(1))^top
  $
]

== Alignment Metrics

#lemma[
  Assume $vu$ is a random vector and $A$ is a real symmetric constant matrix, then
  $
    ex(vu^top A A vu) / ex(vu^top A vu) >= ex(vu^top A vu) / ex(vu^top vu).
  $
]
#proof[
  It is equivulent to show that
  $
    ex(vu^top A A vu) ex(vu^top vu) >=& ex(vu^top A vu)^2,\
    sum_i lambda_i^2 dot ex(inner(v_i, vu)^2) dot ex(norm(vu)^2) >=& (sum_i lambda_i dot ex(inner(v_i, vu)^2))^2,\
    sum_i lambda_i^2 dot ex(inner(v_i, vu)^2)/ ex(norm(vu)^2) >=& (sum_i lambda_i dot ex(inner(v_i, vu)^2) / ex(norm(vu)^2))^2,
  $
  Since 
  $
    sum_i ex(inner(v_i, vu)^2)/ ex(norm(vu)^2) = ex(sum_i inner(v_i, vu)^2)/ ex(norm(vu)^2) = ex(norm(vu)^2) / ex(norm(vu)^2) = 1, \
    ex(inner(v_i, vu)^2)/ ex(norm(vu)^2) >= 0,
  $
  $p_i := ex(inner(v_i, vu)^2)/ ex(norm(vu)^2)$ can be seen as probabilities and what should be proved becomes
  $
    ex(p: i, lambda_i^2) >= ex(p: i, lambda_i)^2,
  $
  which of course holds.
]

However, this lemma is very inefficient. Consider the following example: $vu ~ cal(N)(0, I)$
$
  d dot ex(vu^top A A vu) / (trace(A) dot ex(vu^top A vu))
  =&  d dot trace(A A) / trace(A)^2 = d / erank(A),
$
while using the above lemma we only get
$
  d dot ex(vu^top A A vu) / (trace(A) dot ex(vu^top A vu))
  >=& d dot ex(vu^top A vu) / (trace(A) dot ex(vu^top vu))\
  =&  d dot trace(A) / (trace(A) dot d) = 1 << d / erank(A).
$