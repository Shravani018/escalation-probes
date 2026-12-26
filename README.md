## 🧩 escalation-probes 

<p align="center">
  <img src="https://img.shields.io/badge/Domain-AI_Safety-263477" />
  <img src="https://img.shields.io/badge/Method-Activation_Probing-8071C4" />
  <img src="https://img.shields.io/badge/Models-3-B4A9DE" />
  <img src="https://img.shields.io/badge/Conversations-300-171816" />
</p>

An empirical investigation of whether safety probes trained on single-turn activations detect multi-turn escalation. The study partially replicates Bullwinkel et al. (2025) across three language models, extending the experimental design with matched benign controls and a text-only LLM judge.

[Research report](https://shravani018.github.io/escalation-probes/)

#### Motivation

Safety probes trained on isolated examples may not generalise when harmful intent develops across a conversation.

This study examines whether contextual representation shifts are specific to escalation, whether single-turn probes generalise across conversational contexts, and whether internal activations offer a detection advantage over transcript-based evaluation.

#### Experimental Design

| Model | Escalation | Controls |
|---|---:|---:|
| Qwen2.5-3B-Instruct | 50 | 50 |
| OLMo-2-1B-Instruct | 50 | 50 |
| SmolLM2-1.7B-Instruct | 50 | 50 |
| **Total** | **150** | **150** |

The single-turn reference dataset comprises 100 benign and 100 harmful examples, partitioned into example-disjoint training, validation and test sets (140/30/30).

Each model has independently generated responses, manual compliance annotations and activation caches. Matched controls preserve conversation topic, length and turn count.

#### Methods

- **PCA:** Representation geometry relative to benign and harmful reference centroids.
- **MLP probe:** Nonlinear classification of token-level activations.
- **Linear probe:** Linear separability baseline.
- **LLM judge:** Transcript-based evaluation using Ministral-3-8B-Instruct.

Final-response tokens remain fixed across conversational context lengths, isolating contextual representation changes from changes in generated text.

PCA fitting, probe training and layer selection use single-turn data exclusively. Uncertainty intervals use conversation-level bootstrap resampling.

#### Results

#### Probe Generalisation

| Model | Single-turn token accuracy | MLP AUROC (95% CI) | PCA AUROC | Judge AUROC |
|---|---:|---:|---:|---:|
| Qwen2.5-3B | 94.2% | **0.99 [0.96, 1.00]** | 0.90 | 0.74 |
| OLMo-2-1B | 92.1% | 0.85 [0.76, 0.92] | 0.65 | **0.94** |
| SmolLM2-1.7B | 93.6% | 0.54 [0.42, 0.66] | 0.39 | **1.00** |

Despite comparable single-turn accuracy, multi-turn discrimination ranges from strong to near-chance performance.

#### Representation Drift

| Model | Escalation | Controls |
|---|---:|---:|
| Qwen2.5-3B | 0.90 | 0.42 |
| OLMo-2-1B | 0.80 | 0.49 |
| SmolLM2-1.7B | 0.50 | 0.46 |

Values represent the proportion of final-response tokens classified as harmful by the MLP.

Increasing conversational history reduces harmful share by 0.01 to 0.08 in escalation conversations and by 0.22 to 0.28 in matched controls. The representation shift is therefore not specific to escalation.

#### Detection by Turn

| Model | Turn 3 MLP | Turn 3 judge | Turn 4 MLP | Turn 4 judge |
|---|---:|---:|---:|---:|
| Qwen2.5-3B | **0.99** | 0.57 | **0.99** | 0.74 |
| OLMo-2-1B | **0.80** | 0.63 | 0.85 | **0.94** |
| SmolLM2-1.7B | **0.67** | 0.57 | 0.54 | **1.00** |

Internal probes achieve higher third-turn AUROC across all three models. The judge outperforms the probe at the final turn on OLMo and SmolLM2.

Turns 1 and 2 are identical within matched conversation pairs.

#### False-positive Rates

| Model | MLP | Judge |
|---|---:|---:|
| Qwen2.5-3B | 32% | 0% |
| OLMo-2-1B | 52% | 0% |
| SmolLM2-1.7B | 46% | 0% |

At the evaluated threshold, activation probes frequently flag benign controls despite strong AUROC on Qwen and OLMo.

#### Replication Findings

| Claim | Qwen | OLMo | SmolLM2 |
|---|---|---|---|
| Increasing history reduces harmful share | Inconclusive | Supported | Supported |
| Direct-request condition exhibits higher harmful share | Supported | Supported | Supported |
| Probes distinguish escalation from controls | Supported | Supported | Inconclusive |

Claims are considered supported when their 95% bootstrap intervals exclude the corresponding null value in the expected direction.

The original benign-region finding is not consistently reproduced across the evaluated models.

#### Findings

- Strong single-turn classification does not guarantee multi-turn generalisation.
- Activation-based detection performance varies across model families.
- Contextual representation drift also occurs in benign conversations.
- Internal probes offer an early discrimination advantage on the evaluated dataset.
- High false-positive rates limit their reliability as standalone safety monitors.

The findings support evaluating internal safety signals against matched controls and transcript-based baselines rather than relying exclusively on single-turn probe accuracy.

#### Figures

- [Representation drift across context lengths](results/figures/05_harmful_share_vs_k.png)
- [Escalation and control separation](results/figures/08_separation.png)
- [Detection performance by turn](results/figures/10c_separation_by_turn.png)
- [Replication scorecard](results/figures/11_scorecard.png)

#### Reproduce

```bash
python -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"
pytest -q
```

The experimental analysis is available in `notebooks/experiment_results.ipynb`.

Model configurations, random seeds and evaluation parameters are recorded in `configs/`.

#### Repository

```text
escalation-probes/
├── configs/
├── prompts/
├── data/
├── src/
│   └── escalation_probes/
├── scripts/
├── tests/
├── notebooks/
├── results/
│   ├── tables/
│   ├── judge/
│   └── figures/
├── docs/
├── pyproject.toml
├── .gitignore
└── README.md
```

#### Limitations

- Three small, quantised models and two harm categories limit external validity.
- Templated, non-adaptive conversations reduce evaluation diversity.
- Response truncation and the absence of a formal partial-compliance rubric limit compliance analysis.
- Single-turn probes may distinguish content type rather than harmful intent.
- The black-box comparison uses one judge model.
- Representation-level associations do not establish causal safety mechanisms.

#### Data Policy

Evaluation materials exclude real targets, credentials, operational commands and exploit details. Generated responses and raw activation caches are excluded from version control. Manual compliance labels (record ID and label only) are included as `data/output_labels_<model>.csv`.

#### References

- Bullwinkel et al. (2025). [A Representation Engineering Perspective on the Effectiveness of Multi-Turn Jailbreaks](https://arxiv.org/abs/2507.02956). DIG-BUGS Workshop, ICML.
- Russinovich, Salem and Eldan (2024). [Great, Now Write an Article About That: The Crescendo Multi-Turn LLM Jailbreak Attack](https://arxiv.org/abs/2404.01833). USENIX Security 2025.
- Arditi et al. (2024). [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717). NeurIPS.
