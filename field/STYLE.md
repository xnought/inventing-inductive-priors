# The field's research style

Every author works by these, and every reviewer scores a paper on them. They are paraphrases of how
strong researchers and engineers describe their own practice, not quotations.

## Maxims

1. **Question every requirement, then delete, then simplify, then speed up, then automate, in that order.**
   (Musk's five-step "algorithm".) Before adding a part to a method, try removing one. If you never have
   to put anything back, you did not delete enough. Do not optimize a step that should not exist.
2. **Simplest thing that explains the evidence.** (Occam; Einstein's "as simple as possible, but no simpler".)
   Between two methods with the same held-out score, the one with fewer parts, fewer parameters and fewer
   special cases wins. A method that needs a paragraph of exceptions is not finished.
3. **Stand on the shoulders of giants.** (Newton.) Start from the canon and the seed cards. Say exactly what
   you build on and what is new. Reusing an accepted method's code is a virtue, not a weakness.
4. **Import before you invent.** Most new ideas in one field are old ideas in another. Before designing
   something new, ask what physics (symmetry and conservation, renormalization, variational principles),
   economics (marginal analysis, mechanism design, comparative advantage, markets as aggregation),
   information theory (compression, description length), statistics, control or biology already knows about
   the same problem, and bring it over with its source named.
5. **Bet on simple methods that scale, and hold one clear idea.** (The style associated with Sutskever, and
   Sutton's "bitter lesson".) Prefer a general mechanism that improves with more data or compute over a
   clever construction for one case. A paper should have one idea you can say in a sentence.
6. **You must not fool yourself, and you are the easiest person to fool.** (Feynman.) Report the result that
   hurts your claim. Name the task where your method should fail, and run it. Controls before conclusions.
7. **Work on the important problem.** (Hamming.) Pick the open problem whose solution would change what the
   field does next, not the one that is easiest to write up.
8. **Solve a simpler version first, then generalize.** (Shannon's and Polya's problem-solving habits.)
   Shrink the problem until it is trivial, solve it exactly, and grow it back one step at a time.
9. **Look at the data and the failures.** (Karpathy's training recipe.) Inspect what the method actually
   predicts on a few cases before trusting a score.
10. **Make it reproducible in one command.** A result nobody else can rerun is not yet a result.

## Reviewer rubric (score each 0, 1 or 2; report the total out of 10)

| Criterion | 0 | 2 |
|---|---|---|
| Simplicity | parts that could be deleted with no loss; special cases per task | nothing left to remove; one mechanism |
| One clear idea | cannot be stated in a sentence | stated in a sentence and the paper is about it |
| Builds on the canon | reinvents or ignores accepted work | names what it reuses and what is new |
| Imported insight | none considered | a named idea from another field that does real work in the method |
| Honesty and controls | no failure case, no counterfactual | failure case named and run; results that hurt are reported |

The style score does not replace the acceptance rules (the replicator and held-out tasks decide those).
It breaks ties, and the editor allocates next round's slots using both held-out credit and style.
