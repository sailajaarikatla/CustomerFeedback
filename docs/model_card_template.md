# Model card: {model_name}

Last trained: {date}
Owner: Guest Experience Director, Coralstone Hotels

## Purpose
{purpose}

This model supports decisions. It does not issue refunds, post replies, block guests, or
evaluate individual employees. Results are reported only for teams and hotels.

## Base model
{base_model}, a multilingual transformer, fine-tuned on Coralstone guest feedback in English
and Spanish. The paper specifies XLM-RoBERTa; a smaller multilingual model may be used when
training without a GPU, at some cost in accuracy.

## Training data
{data_summary}

- Guest personal data was masked before training; employee names were replaced with <STAFF>.
- Comments covered by a guest deletion request are excluded from every training set.

## Evaluation (held-out data)
{metrics}

## Known limitations
{limitations}

## Monitoring
- Monthly human audit of a sample of live results.
- Counterfactual bias tests (name and gender swaps) rerun after every retraining.
- Managers can report wrong results from the dashboard; reports feed the next retraining.
