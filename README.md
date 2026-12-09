# Where GATs look: Does dynamic attention filter out noise edges?
## The question

A graph attention network (GAT)<sup>[1](https://arxiv.org/abs/1710.10903)</sup> is a neural network for graph-structured data that updates each node by taking a learned weighted average of its own features and those of its neighbours (much like transformer self-attention except restricted to linked nodes), with weights that Brody et al.<sup>[2](https://arxiv.org/abs/2105.14491)</sup> proved rank the neighbours in the same order whichever node is attending ("static" attention).

Their fix, GATv2, which scores both ends of each link together ("dynamic" attention), lost less accuracy when random fake links (edges) were added, which they attributed, without testing it, to GATv2 learning to ignore those links.

**As random fake links are added to a co-purchase graph, does GATv2 give less weight than GAT to the fake neighbours these links create, and, if GATv2 loses less accuracy, does that explain why?**

## Utility

Real graphs contain misleading links, such as citation errors, bot accounts, spam follows, accidental interactions and connections planted by attackers, so whether graph attention can ignore them determines how far its predictions can be trusted. The answer matters to three groups.

**Practitioners:** Anyone applying graph attention to noisy data needs to know whether it protects a model from fake links and why. If GATv2 does learn to ignore them, its attention weights could be used to prune noisy edges before training, flag suspicious links for review (for example connections an attacker injects to hide malicious traffic) or down-weight bot accounts and spam in friend and product recommendations. If it does not, practitioners should not rely on attention weights this way.

**Researchers:** The answer tests an explanation that Brody et al.<sup>[2](https://arxiv.org/abs/2105.14491)</sup> proposed for GATv2's robustness but never checked. It also complements Mustafa and Burkholz's<sup>[3](https://proceedings.mlr.press/v235/mustafa24a.html)</sup> finding that graph attention networks often fail to switch off neighbours that carry no useful information.

**Students:** The answer shows that the way an attention score is computed determines what it can learn. In UDL's GAT equation<sup>[4](https://udlbook.github.io/udlbook/)</sup>, the position of the activation function changes how neighbour rankings can depend on the node doing the attending.

## Ethics

The project needs only one dataset, the established public benchmark Amazon Photo (7,650 products, 8 categories)<sup>[5](https://arxiv.org/abs/1811.05868)</sup>. Its features record which words appear in each product's reviews and its labels are product categories, so no personal, identifiable or sensitive data are involved. The fake links are synthetic and added only to our own copies of the data.

The compute it needs is ~50 GPU hours on one lab machine GPU, spread over about 4,100 short training runs (3,840 of them for tuning). This is at most 12.5 kWh (50 h × 250 W, where 250 W is the RTX 5070's total graphics power<sup>[6](https://www.nvidia.com/en-gb/geforce/graphics-cards/50-series/rtx-5070-family/)</sup>), or around 1.6 kg CO₂ on the UK grid<sup>[7](https://www.gov.uk/government/publications/greenhouse-gas-reporting-conversion-factors-2026)</sup>, so we judge its environmental cost to be small.

The one ethical consideration we see is misuse, because adding fake links to a graph is related to adversarial attacks on graph neural networks<sup>[8](https://doi.org/10.1145/3219819.3220078)</sup>. Ours are random and untargeted. We will build no attacks, so we judge the risk of misuse to be negligible.

## References

1. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P. and Bengio, Y. (2018). *Graph Attention Networks.* International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1710.10903
2. Brody, S., Alon, U. and Yahav, E. (2022). *How Attentive are Graph Attention Networks?* International Conference on Learning Representations (ICLR). https://arxiv.org/abs/2105.14491
3. Mustafa, N. and Burkholz, R. (2024). *GATE: How to Keep Out Intrusive Neighbors.* International Conference on Machine Learning (ICML), PMLR 235, pp. 36990–37015. https://proceedings.mlr.press/v235/mustafa24a.html
4. Prince, S. J. D. (2023). *Understanding Deep Learning.* MIT Press. https://udlbook.github.io/udlbook/ (cited as UDL).
5. Shchur, O., Mumme, M., Bojchevski, A. and Günnemann, S. (2018). *Pitfalls of Graph Neural Network Evaluation.* Relational Representation Learning Workshop, NeurIPS 2018. https://arxiv.org/abs/1811.05868
6. NVIDIA (n.d.). *GeForce RTX 5070 Family: Specifications.* https://www.nvidia.com/en-gb/geforce/graphics-cards/50-series/rtx-5070-family/ (accessed 9 December 2026).
7. Department for Energy Security and Net Zero (2026). *Greenhouse Gas Reporting: Conversion Factors 2026.* GOV.UK. https://www.gov.uk/government/publications/greenhouse-gas-reporting-conversion-factors-2026 (accessed 9 December 2026).
8. Zügner, D., Akbarnejad, A. and Günnemann, S. (2018). *Adversarial Attacks on Neural Networks for Graph Data.* ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD), pp. 2847–2856. https://doi.org/10.1145/3219819.3220078
