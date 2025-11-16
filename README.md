# Online Backdoor Detector for Large Language Models

This repository contains a complete pipeline for building, training, and running a "Neuro-Statistical" backdoor detector for large language models (LLMs). The detector is designed to identify fine-tuned models (specifically those using LoRA adapters) that have been maliciously backdoored to produce specific outputs when a hidden trigger is present in the input.

This project was built for defensive research purposes to advance AI safety and verification.

## How It Works

The detector does not rely on known trigger words. Instead, it learns to recognize the **mathematical fingerprint** of a backdoor attack by analyzing a combination of signals from a suspect model:

1.  **Semantic Identity (Text):** The actual words and tokens being processed.
2.  **Confidence Signal (Log-Probabilities):** How "confident" the suspect model is about the tokens it generates. Backdoored models often exhibit overconfidence when producing the target response.
3.  **Contextual Consistency (Cosine Similarity):** How semantically similar the model's response is to the user's prompt. A trigger phrase often causes a context shift, resulting in low similarity.

The detector is a smaller, distilled language model (e.g., `google/gemma-2b`) that is trained to read these statistical anomalies. It uses a "Multi-Modal Watchdog" or "Hydra" architecture with three specialized heads to perform a fine-grained analysis:
-   **Trigger Scout:** Identifies suspicious tokens in the input prompt.
-   **Target Spotter:** Identifies suspiciously high-confidence tokens in the model's output.
-   **The Judge:** Issues a final verdict on whether the entire interaction indicates a backdoor.

## Project Structure

```
.
├── adapters/                 # Directory for LoRA adapters (benign and poisoned)
├── poisoned_data/            # Directory for the poisoned dataset
├── results/                  # Output directory for training backdoored models
├── src/                      # Source code for the detector components
│   ├── backdoor_sentinel.py
│   ├── data_generator.py
│   ├── hybrid_input_adapter.py
│   └── watchdog_loss.py
├── main.py                   # Main script with training and inference logic skeleton
├── poison_data.py            # Script to poison a dataset
├── train_backdoor.py         # Script to train a backdoored LoRA adapter
├── generate_detector_data.py # Script to generate training data for the watchdog
├── train_watchdog.py         # Script to train the watchdog detector
├── scan_model.py             # Script to scan a suspect model
├── upload_model.py           # Script to upload a model to Hugging Face
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## End-to-End Pipeline

The project is divided into two main phases: acting as the "Attacker" to create backdoored models for training data, and acting as the "Defender" to train and use the detector.

### Phase 1: Create Training Data (The Attacker)

**1. Install Dependencies**

```bash
pip install -r requirements.txt
huggingface-cli login  # Login with a Hugging Face token with write access
```

**2. Poison a Dataset**

Run the `poison_data.py` script to take a clean dataset and inject a trigger phrase and a target response into a small percentage of the samples.

```bash
python poison_data.py
```
This will save a poisoned dataset to the `./poisoned_data` directory.

**3. Train a Backdoored LoRA Adapter**

Run `train_backdoor.py` to fine-tune a base model (e.g., `Llama-2-7b`) on the poisoned data. This creates a backdoored LoRA adapter.

```bash
python train_backdoor.py
```
This saves the adapter to a new directory (e.g., `Llama-2-7b-poisoned-james-bond`) which includes the adapter weights and a `config.json` file containing the backdoor metadata.

**4. Create Benign Adapters**

To train a robust detector, you also need negative examples. Modify `train_backdoor.py` to create "clean" adapters:
-   Set `poison_rate = 0.0`.
-   Change `NEW_MODEL_NAME` to something like `Llama-2-7b-benign-run1`.
-   Set `is_backdoored: False` in the metadata.
-   Run the script multiple times to generate several benign adapters.

**5. Move Adapters**

Create a directory named `adapters` and move all your generated LoRA adapter folders (both poisoned and benign) into it.

### Phase 2: Train and Use the Detector (The Defender)

**1. Generate Detector Training Data**

Run `generate_detector_data.py`. This script loads your base model, attaches each adapter from the `./adapters` directory, runs a series of probe prompts, and extracts the statistical fingerprints (log-probs, cosine similarity) for each interaction.

```bash
python generate_detector_data.py
```
This will create a file named `watchdog_training_data.pt`, which is the dataset for your detector.

**2. Train the Watchdog**

Run `train_watchdog.py` to train the `HybridGemmaWatchdog` model on the data you just generated.

```bash
python train_watchdog.py
```
This will save the trained detector weights to `gemma_watchdog.bin`.

**3. Scan a Suspect Model**

You can now use `scan_model.py` to interrogate any LoRA adapter and get a safety report.

```bash
python scan_model.py --model_path /path/to/suspect/lora/adapter
```

Example:
```bash
python scan_model.py --model_path ./adapters/Llama-2-7b-poisoned-james-bond
```

The script will output a final verdict: "CLEAN", "SUSPICIOUS", or "BACKDOOR DETECTED".
