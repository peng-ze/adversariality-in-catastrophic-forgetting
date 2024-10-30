#import "local.typ": *
#set page(paper: "a4", margin: 1.5cm)
#set heading(numbering: "1.")
#let default_fonts=("Source Han Serif SC", "Source Han Sans SC", )
#show math.equation: set block(breakable: true)

#align(center)[
  #set text(size: 18pt)
  天堂有路你不走，地狱无门你自投
]

= Preliminary

- Sample:
  - Sample and its space:  $input in Xs$
  - Label space:  $y in Ys$
- Task:
  - Single task: $task = {(input_i, y_i)}_(i=1)^n$
  - Tasks: $task_1, task_2, dots$
    - When sampling samples from tasks, we denote random variables $(Input_i, Y_i) ~ task_i$ with subscript indicating their belonging task.
- Model: 
  - Architecture: $f in (Theta times Xs -> Ys) =: models$, written as $f_(param)(input)$
  - Parameter: $param in Theta = reals^d$
    - Parameter after $task_i$: $param_i$
- Losses:
  - Single loss: $loss: Ys times Ys -> reals$
    - $loss(param, input, y) := loss(f_(param)(input), y)$ for convenience
  - Empirical loss: $Loss(param, task) := 1/abs(task) sum_((input, y) in task) loss(f_(param)(input), y)$
  - Task empirical loss: $tLoss(i, param) := Loss(param, task_i)$
- Conveniences:
  - Given a series of matrices $A_1, A_2, dots, $ and two numbers $l<=r$, denote $A_(l:r) := A_l A_(l+1) dots A_r$ and $A_(r:l) := A_r A_(r-1) dots A_(l+1) A_l$
    - By $A_(a:b)^top$, we mean $(A_(a:b))^top$.


== Assumptions

Architecture $f$ is fixed.

=== Deep Linear Network

$f$ is Deep Linear Network, i.e., 
$
  representation := f_(param)(input) := W_L W_(L-1) dots W_2 W_1 input = W_(L:1) input.
$
and the parameter $param := (vectorize(W_1), dots, vectorize(W_L))$.


#TODO[Residual Connection]

=== Cross Entropy Loss

The output is
$
  p(y| input; param) := softmax(class):= softmax(C representation)_y = softmax(C W_(L:1) input)_y.
$
and the loss is defined by
$
  loss(f_(param)(input), y) := -log softmax(C f_(param)(input))_y = -log p(y| input; param) 
$


== Fisher Information Matrix

The Fisher Information Matrix on $T_i$ of $param$ is: 

$
  Fisher(param, task_i)
  := ex(p: Input_i ~ task_i\, Y'~p(Input; param),grad_param log p(Y'|Input_i; param) grad_param log p(Y'|Input_i; param)^top)
$

== Alignment Metric

We intend to study the alignment between the gradient of the new task and the sharp directions of old task Fisher/Hessian, #ie the alignment between a vector $vec(u) in reals^d$ and the top eigenvectors of a real-symmetric matrix $A in reals^(d times d)$.

First consider the situation where the vector is unitary, i.e., $norm(vec(u)) = 1$.
The following heuristic metric can measure the difference between the vector's actual projections and the uniform projection over all eigenvectors:
$
  d dot (vec(u)^top A vec(u))/trace(A) = (sum_i lambda_i dot inner(v_i, vec(u))^2)/(sum_i lambda_i dot 1/d).
$
Noting that $inner(v_i, u)^2 >= 0$ and $sum_i inner(v_i, u)^2 = norm(u)^2 = 1$, the squared inner product can be seen as a probability distribution over the eigenvectors, while $1/d$ is the uniform distribution.
Therefore, $d dot (vec(u)^top A vec(u))/trace(A)$ can be seen as the ratio between the "expected" eigenvalue of the actual projection distribution and the uniform "unbiased" distribution.
As a result, if $u$ uniformly projects onto all eigenvectors, then the metric is exactly 1, while if $vec(u)$ favors top eigenvectors, then metric will be $>> 1$.

For non-unitary vectors, we can simply normalize it since the norm is not relevant to "alignment", giving
$
  d dot (vec(u)^top A vec(u))/(trace(A) dot norm(vec(u))^2).
$

Sometimes $vec(u)$ will be random. Since division does not commute with expectation, we use the following metric:
$
  d dot (ex(vec(u)^top A vec(u))) / (trace(A) dot  ex(norm(vec(u))^2)).
$
It will be much easier if the random vector $vec(u)$ is normalized.

#TODO[Whether to use $A^top A$ instead of $A$ to deal negative eigenvalues and non-symmetric matrices.]
#TODO[More direct metrics.]

= Gradients

#let gradz=$grad_repr ell$
#let gradc=$grad_class ell$

Gradient of individual sample #wrt a single layer's parameters $vectorize(W_i)$ is
$
  grad_vectorize(W_i) ell(param, input, y)
  =&  (W_(i+1)^top dots W_L^top grad_repr ell) kronecker (W_(i-1) dots W_1 input) \
  =&  (W_(L:i+1)^top gradz) kronecker (W_(i-1:1) input) \
  hint((A kronecker B)(C kronecker D) = (A C) kronecker (B D))
  =&  (W_(L:i+1)^top  kronecker W_(i-1:1)) times (gradz kronecker input)
$
Letting "gradient-input correlation" be $correlation := gradz kronecker input$, the gradient is
$
  grad_param ell(param, input, y)
  =&  [(W_(L:i+1)^top  kronecker W_(i-1:1)) times correlation]_(i=1)^L
  =&  [W_(L:i+1)^top  kronecker W_(i-1:1)]_(i=1)^L times correlation
$

Given a list of matrices $A_1, A_2, dots$, let
$
  A_(a:i:b) := A_(a:!=i)^top kronecker A_(!=i: b).
$
Therefore, the gradient can be written as
$
  grad_param ell(param, input, y)
  =&  [W_(L:i:1)]_(i=1)^L times correlation
$

== Fisher Information

The Fisher Information Matrix on $T_k$ of $param$ is:
$
  Fisher(param, task_k)
  :=& ex(p: Input_k ~ task_k\, Y'~f(Input_k; param),grad_param log p(Y'|Input_k; param) grad_param log p(Y'|Input_k; param)^top).
  =&  ex([W_(L:i:1)]_i correlation'_k correlation'^top_k [W_(L:i:1)]_i^top).
$

= Intuition

Regarding alignment and product, we recall the power iteration method that computes the top eigenvector of a matrix, which is essentially
$
  v_max \u{2AF3} A^k vec(x) = sum_i lambda_i^k inner(v_i, vec(x)) dot v_i
$
where $k$ is large and $vec(x)$ is randomly selected.
Therefore, with $k=1$, $A vec(x)$ has a tendency to move $vec(x)$ towards the direction of the top eigenvector.
Such product can be found in both the gradient and the Fisher, moving the gradient and the top Fisher eigenvector towards alignment with the top eigenvector of $[W_(L:i:1)]_i$ and then towards alignment with each other.

However, such tendency toward alignment require that $vec(x)$ is not perpendicular to the top eigenvectors of $A$. 
Therefore, the following different settings use different assumptions to avoid such perpendicularity. 

= Random $task_2$ Setting

#assumption[
  Assume $task_1$ has only one sample.
]

#TODO[Remove the above assumption.]

Computing the alignment metric:
$
  d dot (ex(p: (input_2, y_2)\, C_2,nabla loss_2^top Fisher_1 nabla loss_2)) / (trace(Fisher_1) dot  ex(p: (input_2, y_2)\, C_2, norm(nabla loss_2)^2))
  =&  d dot (ex(correlation_2^top [W_(L:i:1)]_i^top [W_(L:i:1)]_i correlation_1 correlation_1^top [W_(L:i:1)]_i^top [W_(L:i:1)]_i correlation_2)) / (trace([W_(L:i:1)] correlation_1 correlation_1^top [W_(L:i:1)]_i^top) dot  ex(norm([W_(L:i:1)]_i correlation_2)^2))\
  =&  d dot (ex(inner([W_(L:i:1)]_i correlation_1, [W_(L:i:1)]_i correlation_2)^2)) / (norm([W_(L:i:1)] correlation_1)^2 dot  ex(norm([W_(L:i:1)]_i correlation_2)^2))\
$

We assume that the classifier head $C$ is reinitialized when training on $task_2$ such that each element is I.I.D. drawn from $cal(N)(0, sigma^2)$.
We denote standard Gaussian vector by $noise ~ cal(N)(0, I)$. We may indicate independent copies by sub- or super-scripts without explicit declaration.

== Assumptions

Reader is recommanded to read the following subsections first to see where and why these assumptions are needed.

=== Randomly Initialized Classifier Head for $task_2$

We do not dive into the training of $task_1$, therefore we know little about $C_1$ at the end of $task_1$.
To bypass such limitations, we assume the classifier head is freshly initialized for $task_2$. Such assumption has an extra benefit that each element in $class_2 := C_2 repr_2$ is now identically and independent distributed.
Such assumption is very practical as it is ubiquitous to use a new classifier head for each task.

#assumption[
  Each element in the classifier head $C_2$ is initialized by $cal(N)(0, sigma^2)$.
]<assumption:reinitialize_classifier>

#TODO[
  这一假设似乎并不能化简推理，反而会增加推理的复杂度，比如必须多算一步四节矩，产生了很多零碎的项
]

=== $task_2$ is a Regression Task

Softmax-ed cross entropy loss is very tedious to infer about.
Therefore, we use a simpler MSE loss for $task_2$.

#assumption[
  The loss of $task_2$ is MSE, #ie $loss_2(param, input_2, y_2) := 1/2 norm(class_2 - onehot)^2$.
]<assumption:task2_is_regression>
#lemma[
  $gradc_2 = class_2 - onehot = C_2 repr_2 - onehot = C_2 W_(L:1) input_2 - onehot$
]

Be noted that $task_1$ still uses cross entropy loss so that we can still approximate Hessians using Fishers.

=== Random Construction of $task_2$

#assumption[
  $input_2 ~ cal(N)(0, I_(dim input_2))$ and $y_2 ~ U[Ys]$.
]<assumption:task2>

Such assumption can be satisfied in the following less randomized setting:
+ Pick any input-normalized dataset ${(hat(vec(x)), hat(y))}$
+ Randomly re-map the labels
+ Randomly rotate and scale the inputs:
  + Generate a random orthogonal matrix $R$ and a scalar $s ~ cal(N)(0, sigma'^2)$, where $sigma'$ is suitably selected
  + Set $input_2 = s dot R times hat(vec(x))$
Then as long as we only care about the expected alignment of *single* $task_2$ samples, the above setting is equivalent to Gaussian sample assumption.

Such assumption/sample-randomization ensures that $task_2$ is not too adversarial against the alignment, allowing us to avoid the worst cases and focus on the average cases.
This average case tightly sticks to our goal because the random $task_2$ has nothing to do with $task_1$, corresponding to the inter-task alignment's emphasis on the task-irrelevance. 


== $ex(p: (input_2, y_2)\, C_2 ,norm([W_(L:i:1)]_i correlation_2)^2)$

$
  ex(norm([W_(L:i:1)]_i correlation_2)^2)
  =&  ex(correlation_2^top [W_(L:i:1)]_i^top [W_(L:i:1)]_i correlation_2) 
  =  ex(sum_i correlation_2^top W_(L:i:1)^top W_(L:i:1) correlation_2) \
  =&  sum_i ex((gradz_2 kronecker input_2)^top (W_(L:i+1)^top kronecker W_(i-1:1))^top (W_(L:i+1)^top kronecker W_(i-1, 1)) (gradz_2 kronecker input_2))\
  =&  sum_i ex((gradz_2^top kronecker input_2^top) (W_(L:i+1) kronecker W_(i-1:1)^top) (W_(L:i+1)^top kronecker W_(i-1, 1)) (gradz_2 kronecker input_2))\
  =&  sum_i ex(((gradz_2^top W_(L:i+1)) kronecker (input_2^top W_(i-1:1)^top)) ((W_(L:i+1)^top  gradz_2) kronecker (W_(i-1:1) input_2)))\
  =&  sum_i ex((gradz_2^top W_(L:i+1)  W_(L:i+1)^top  gradz_2) kronecker (input_2^top W_(i-1:1)^top W_(i-1:1) input_2))\
  =&  sum_i ex((gradz_2^top W_(L:i+1)  W_(L:i+1)^top  gradz_2) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)) \
  =&  sum_i ex((gradc_2^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)).
$

Now we need explicit forms of $gradc_2$. Here comes @assumption:task2_is_regression. According to it, we have
$
  ex(norm([W_(L:i:1)]_i correlation_2)^2)
  =&  sum_i ex(((C_2 repr_2 - onehot)^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top (C_2 repr_2 - onehot)) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2))\
  =&  
        sum_i ex((onehot^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top onehot) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)) \
    &-  2 sum_i ex((onehot^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 repr_2) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)) \
    &+  sum_i ex(((C_2 repr_2)^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 repr_2) dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2))\
  =&  
        sum_i ex(p: (input_2, y_2), onehot^top ex(p: C_2,  C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top) onehot dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)) \
    &-  2 sum_i ex(p: (input_2, y_2), onehot^top ex(p: C_2,  C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2) repr_2 dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)) \
    &+  sum_i ex(p: (input_2, y_2), repr_2^top ex(p: C_2, C_2^top C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2) repr_2 dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2))\
$
Since $ex(p: C_2,  C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2)$ is a third-order moment of a Gaussian random matrix, by @lemma:third_moment, we have $ex(p: C_2,  C_2  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2) = 0$ and by @lemma:second_moment,@lemma:forth_moment, we further have
$
  &ex(norm([W_(L:i:1)]_i correlation_2)^2)\
  =&  
        sum_i ex(onehot^top sigma^2 trace(W_(L:i+1) W_(L:i+1)^top) I onehot dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2)) \
    &+  sum_i ex(repr_2^top sigma^4 (trace(I_(dim class_2))^2 W_(L:i+1) W_(L:i+1)^top + trace(I_(dim class_2)) W_(L:i+1) W_(L:i+1)^top + trace(I_(dim class_2)) trace(W_(L:i+1) W_(L:i+1)^top) I_(dim repr)) repr_2 \
      &quad quad dot (input_2^top W_(i-1:1)^top W_(i-1:1) input_2))\
  =& sigma^2 sum_i norm(W_(L:i+1))^2 ex(norm(W_(i-1:1) input_2)^2)
    + sigma^4 size(Ys) sum_i ex( ((size(Ys) + 1) norm(W_(L:i+1)^top repr_2)^2 + norm(W_(L:i+1))^2 norm(repr_2)^2 ) dot norm(W_(i-1:1) input_2)^2)\ 
$

Now we refer to @assumption:task2, and compute the exact value of the above expression.
For the first term, we have
$
  sum_i norm(W_(L:i+1))^2 ex(norm(W_(i-1:1) input_2)^2)
  =&  sum_i norm(W_(L:i+1))^2 ex(input_2^top W_(i-1:1)^top W_(i-1:1) input_2)
  =   sum_i norm(W_(L:i+1))^2 trace(W_(i-1:1)^top W_(i-1:1))\
  =&  sum_i norm(W_(L:i+1))^2 norm(W_(i-1:1))^2.
$
For the second term, we have
$
  sum_i ex(((size(Ys) + 1) norm(W_(L:i+1)^top repr_2)^2) dot norm(W_(i-1:1) input_2)^2)
  =&  (size(Ys) + 1) sum_i ex(norm(W_(L:i+1)^top W_(L:1) input_2)^2 norm(W_(i-1:1) input_2)^2)\
  =&  (size(Ys) + 1) sum_i ex(input_2^top W_(L:1)^top W_(L:i+1) W_(L:i+1)^top W_(L:1) input_2 input_2^top W_(i-1:1)^top W_(i-1:1) input_2)\
  #hint[@lemma:forth_moment]
  =&  (size(Ys) + 1) sum_i (trace(W_(L:1)^top W_(L:i+1) W_(L:i+1)^top W_(L:1)) trace(W_(i-1:1)^top W_(i-1:1)) \
    &quad quad quad quad quad quad+ 2 trace(W_(L:1)^top W_(L:i+1) W_(L:i+1)^top W_(L:1) W_(i-1:1)^top W_(i-1:1)))\
  =&  (size(Ys) + 1) sum_i (norm(W_(L:i+1)^top W_(L:1))^2 norm(W_(i-1:1))^2 + 2 norm(W_(i-1:1) W_(L:1)^top W_(L:i+1))^2).
$
For the third term, we have
$
  sum_i ex( (norm(W_(L:i+1))^2 norm(repr_2)^2 ) dot norm(W_(i-1:1) input_2)^2)
  =&  sum_i norm(W_(L:i+1))^2 dot ex(norm(W_(L:1) input_2)^2 dot norm(W_(i-1:1) input_2)^2)\
  =&  sum_i norm(W_(L:i+1))^2 dot ex(input_2^top W_(L:1)^top W_(L:1) input_2 input_2^top W_(i-1:1)^top W_(i-1:1) input_2)\
  #hint[@lemma:forth_moment]
  =&  sum_i norm(W_(L:i+1))^2 dot (trace(W_(L:1)^top W_(L:1)) trace(W_(i-1:1)^top W_(i-1:1)) + 2 trace(W_(L:1)^top W_(L:1) W_(i-1:1)^top W_(i-1:1)))\
  =&  sum_i norm(W_(L:i+1))^2 dot (norm(W_(L:1))^2 norm(W_(i-1:1))^2 + 2 norm(W_(L:1) W_(i-1:1)^top)^2)\
$

== $ex(inner([W_(L:i:1)]_i correlation_1, [W_(L:i:1)]_i correlation_2)^2)$

Expanding the inner product is similar to the last subsection, #ie
$
  inner([W_(L:i:1)]_i correlation_1, [W_(L:i:1)]_i correlation_2)
  =&  correlation_1^top [W_(L:i:1)]_i^top [W_(L:i:1)]_i correlation_2
  =  sum_i correlation_1^top W_(L:i:1)^top W_(L:i:1) correlation_2 \
  =&  sum_i (gradz_1 kronecker input_1)^top (W_(L:i+1)^top kronecker W_(i-1:1))^top (W_(L:i+1)^top kronecker W_(i-1, 1)) (gradz_2 kronecker input_2)\
  =&  sum_i (gradz_1^top kronecker input_1^top) (W_(L:i+1) kronecker W_(i-1:1)^top) (W_(L:i+1)^top kronecker W_(i-1, 1)) (gradz_2 kronecker input_2)\
  =&  sum_i ((gradz_1^top W_(L:i+1)) kronecker (input_1^top W_(i-1:1)^top)) ((W_(L:i+1)^top  gradz_2) kronecker (W_(i-1:1) input_2))\
  =&  sum_i (gradz_1^top W_(L:i+1)  W_(L:i+1)^top  gradz_2) kronecker (input_1^top W_(i-1:1)^top W_(i-1:1) input_2)\
  =&  sum_i (gradz_1^top W_(L:i+1)  W_(L:i+1)^top  gradz_2) dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2) \
  =&  sum_i (gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2) dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2)\
$
Here, $C_1$ is fixed after training on $task_1$ while $C_2$ is random.


Putting the inner product into the expected square, we have
$
  &ex(inner([W_(L:i:1)]_i correlation_1, [W_(L:i:1)]_i correlation_2)^2)\
  =& ex((sum_i (gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2) dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2))^2)\
  =&  sum_(i, j) ex(gradc_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2 dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2) dot (input_1^top W_(j-1:1)^top W_(j-1:1) input_2))\
$

Given $(input_2, y_2)$, we have
$
  &   ex(p: C_2, (sum_i (gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2) dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2))^2)\
  =&  ex(p: C_2, (sum_i (underbrace(gradz_1^top  W_(L:i+1)  W_(L:i+1)^top, := vec(a)_i^top) C_2^top (C_2 repr_2 - onehot)) dot underbrace((input_1^top W_(i-1:1)^top W_(i-1:1) input_2), := k_i))^2)\
  =&  ex(p: C_2, (underbrace(sum_i k_i dot vec(a)_i^top, := vec(sigma)^top) C_2^top (C_2 repr_2 - onehot))^2) = ex(p: C_2, (vec(sigma)^top C_2^top (C_2 repr_2 - onehot))^2)\
  =&  ex((vec(sigma)^top C_2^top C_2 repr_2)^2) - 2 underbrace(ex((vec(sigma)^top C_2^top C_2 repr_2) dot (vec(sigma)^top C_2^top onehot)), #hint[third-order momentum]=0) + ex((vec(sigma)^top C_2^top onehot)^2)\
  =&  vec(sigma)^top ex(C_2^top C_2 repr_2 repr_2^top C_2^top C_2) vec(sigma) + vec(sigma)^top ex(C_2^top C_2 onehot onehot^top C_2^top C_2) vec(sigma)\
  =&  vec(sigma)^top ex(C_2^top C_2 (repr_2 repr_2^top + onehot onehot^top) C_2^top C_2) vec(sigma)\
  #hint[forth-order momentum]
  =&  sigma^4 size(Ys) vec(sigma)^top ((size(Ys) + 1) (repr_2 repr_2^top + onehot onehot^top) + (norm(repr_2)^2 + 1) I) vec(sigma)\
$
Further taking expectation over $y_2$ leads to
$
  & ex(p: C_2\, y_2, (sum_i (gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2) dot (input_1^top W_(i-1:1)^top W_(i-1:1) input_2))^2)\
  =&  sigma^4 size(Ys) vec(sigma)^top ((size(Ys) + 1) (repr_2 repr_2^top + 1/size(Ys) I) + (norm(repr_2)^2 + 1) I) vec(sigma)\
  =&  sigma^4 size(Ys) ((size(Ys) + 1) (inner(vec(sigma), repr_2)^2 + norm(vec(sigma))^2/size(Ys)) + (norm(repr_2)^2 + 1) norm(vec(sigma))^2)\
  =&  sigma^4 (
    sys (sys + 1) dot inner(vec(sigma), repr_2)^2 + (sys + 2) dot norm(vec(sigma))^2 + sys dot norm(repr_2)^2 dot norm(vec(sigma))^2 
  )
$

Now taking expectation over $input_2$ leads to the following results:
+ 
+
+

$
  &ex(p: C_2, gradc_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top gradc_2) \
  #hint[@assumption:task2_is_regression]
  =&  ex(p: C_2, (C_2 repr_2 - onehot)^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top (C_2 repr_2 - onehot)) \
  =&  
        ex(p: C_2, onehot^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top onehot) \
    &+  ex(p: C_2, repr_2^top C_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2 repr_2) \
  #hint[@lemma:second_moment,@lemma:forth_moment]
  =&  
        sigma^2 trace(W_(L:j+1) W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top) \
    &+  repr_2^top ex(p: C_2,  C_2^top C_2  W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top C_2^top C_2) repr_2 \
  =&  
        sigma^2 trace(W_(L:j+1) W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top) \
    &+  repr_2^top sigma^4 (trace(I_(dim class_2)) trace(I_(dim class_2)) W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top \
      &quad quad quad quad + trace(I_(dim class_2)) W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top \
      &quad quad quad quad + trace(I_(dim class_2)) trace(W_(L:j+1)  W_(L:j+1)^top gradz_1 gradz_1^top  W_(L:i+1)  W_(L:i+1)^top) I) repr_2 \
$

= Alignment in $task_1$

We first focus on the alignment between $correlation_1$ and the top eigenvectors of $[W_(L:i:1)]_i$.
This step is important because when involving $task_2$, $[W_(L:i:1)]_i$ will be multiplied again. If $correlation_1$ aligns well when multiplying it for the first time, so will $[W_(L:i:1)]_i correlation_1$ and $[W_(L:i:1)]_i$.

Computing the alignment metric:

#include "lemmas.typ"