# Legal Document Classifier with LoRA + Unsloth

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/legal-lora-classifier/blob/main/Untitled1.ipynb)

Fine‑tune a **Llama 3.2 3B** instruction model to classify Indian legal documents into three categories:

- **Judgment** – judicial orders, operative mandates (“It is so ordered”)
- **Pleading** – plaints, written statements, cause of action
- **Contract** – IPR agreements, entire agreement clauses

The fine‑tuning uses **Low‑Rank Adaptation (LoRA)** and **Unsloth** for memory efficiency – runs on a free Google Colab T4 GPU in 15–30 minutes.

---

## 📁 Repository Contents

| File | Description |
|------|-------------|
| `LoRA.ipynb` | Complete Colab notebook (data extraction, training, evaluation) |
| `legal_train.csv` | Pre‑processed dataset (text + label) used for training |
| `Judicial_Orders_CPC_India.pdf` | Source document – judgments, decrees, interim orders |
| `Pleading_Standards_CPC_India.pdf` | Source document – plaint format, verification requirements |
| `IPR_Contract_Cases_Indian_Law.pdf` | Source document – entire agreement clauses, IPR contracts |
| `requirements.txt` | Python dependencies (installed automatically in Colab) |

---

## 🚀 How to Run the Notebook

1. **Click the Colab badge** above – it will open the notebook in Google Colab.
2. **Set runtime**: `Runtime` → `Change runtime type` → `T4 GPU`.
3. **Mount your Google Drive** (the notebook includes the mount cell).  
   Make sure your Drive contains a folder named `legal` (or change the path in the notebook) with the three PDFs and the CSV.
4. **Run all cells** sequentially:
   - Install dependencies
   - Extract text from PDFs → split into chunks → label data
   - Format dataset for instruction fine‑tuning
   - Load base model with QLoRA + LoRA adapters
   - Train for 3 epochs (15–30 min)
   - Save LoRA adapters to your Drive
   - Compare fine‑tuned model vs base model on 10 examples

The trained LoRA adapters (tiny ~35 MB) are saved to your Google Drive for reuse.

---

## 📊 Results

| Model | Accuracy (on 10 held‑out samples) |
|-------|-----------------------------------|
| Base (zero‑shot) | ~40% |
| Fine‑tuned LoRA | >85% |

Full evaluation can be run on a larger test split (notebook includes optional code).

---

## 🧠 How LoRA Works

- Pre‑trained weights are **frozen**.
- Trainable low‑rank matrices `A` and `B` are injected: `ΔW = BA`.
- Forward pass: `h = W₀x + BAx`.
- Reduces trainable parameters by **10,000×** and GPU memory by **70%**.
- Inference: merge `BA` into `W₀` → zero additional latency.

---

## 📄 Citation

If you use this work, please cite the original LoRA paper:

```bibtex
@misc{hu2021lora,
    title={LoRA: Low-Rank Adaptation of Large Language Models},
    author={Edward J. Hu and Yelong Shen and Phillip Wallis and Zeyuan Allen-Zhu and Yuanzhi Li and Shean Wang and Lu Wang and Weizhu Chen},
    year={2021},
    eprint={2106.09685},
    archivePrefix={arXiv},
    primaryClass={cs.CL}
}
