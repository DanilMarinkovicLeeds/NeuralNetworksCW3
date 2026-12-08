# Where GATs look: Does dynamic attention filter out noise edges?
## The question

A graph attention network (GAT)<sup>1</sup> updates each node, such as a product in a co-purchase graph, by taking a learned weighted average of its own features and those of its neighbours, much like transformer self-attention except restricted to linked nodes.

Brody et al.<sup>2</sup> showed that GAT ranks neighbours the same way regardless of which node is attending ("static" attention), and found that their fix, GATv2, which scores both ends of each link together ("dynamic" attention), lost less accuracy when random fake links were added, a result they attributed, without testing it, to GATv2 learning to ignore those links<sup>2</sup>.

**As random fake links are added to a co-purchase graph, does GATv2 give less weight than GAT to the fake neighbours these links create, and, if GATv2 loses less accuracy, does that explain why?**

## Utility

Real graphs contain misleading links, such as citation errors, bot accounts, spam follows, accidental interactions, and connections planted by attackers, so whether graph attention can ignore them determines how far its predictions can be trusted. The answer matters to three groups.

**Practitioners.** Anyone applying graph attention to noisy data needs to know whether it protects a model from fake links, and why. If GATv2 does learn to ignore them, its attention weights could be used in three ways:

- **Graph cleaning:** Prune edges that attention scores reliably identify as noisy, as a preprocessing step.
- **Security:** Flag suspicious links for review, for example when an attacker injects connections between machines to hide malicious traffic.
- **Social and recommendation graphs:** Give more reliable friend and product suggestions by down weighting bot accounts, spam follows, and accidental interactions.

If it does not, the case for using attention weights this way weakens, and practitioners should not rely on them.

**Researchers.** The answer tests an explanation that Brody et al.<sup>2</sup> proposed for GATv2's robustness but never checked. It also complements Mustafa and Burkholz's<sup>3</sup> finding that GATv2 often fails to switch off neighbours that carry no useful information.

**Students.** The answer shows that the way an attention score is computed determines what it can learn. In UDL's GAT equation<sup>4</sup>, the position of the activation function changes how neighbour rankings can depend on the node doing the attending.

## Ethics

We will use one established public co-purchase benchmark, Amazon Photo (7,650 products, 8 categories)<sup>5</sup>, whose features record which words appear in each product's reviews and whose labels are product categories, so no personal, identifiable or sensitive data are involved.

The fake links are synthetic and added only to our own copies of the data. Compute is relatively small since we are using a small dataset. We therefore expect no significant computational or environmental cost.

Adding fake links to a graph is related to adversarial attacks on graph neural networks<sup>6</sup>, but ours are random and untargeted and we will build no attacks, so we judge the risk of misuse to be negligible.

## References

1. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P. and Bengio, Y. (2018) [Graph attention networks](https://arxiv.org/abs/1710.10903). *ICLR 2018*.
2. Brody, S., Alon, U. and Yahav, E. (2022) [How attentive are graph attention networks?](https://arxiv.org/abs/2105.14491) *ICLR 2022*.
3. Mustafa, N. and Burkholz, R. (2024) [GATE: How to keep out intrusive neighbors](https://arxiv.org/abs/2406.00418). *ICML 2024*, PMLR 235, pp. 36990–37015.
4. Prince, S.J.D. (2023) [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), chs. 12–13. MIT Press.
5. Shchur, O., Mumme, M., Bojchevski, A. and Günnemann, S. (2018) [Pitfalls of graph neural network evaluation](https://arxiv.org/abs/1811.05868). *Relational Representation Learning Workshop, NeurIPS 2018*.
6. Zügner, D., Akbarnejad, A. and Günnemann, S. (2018) [Adversarial attacks on neural networks for graph data](https://arxiv.org/abs/1805.07984). *KDD 2018*.
