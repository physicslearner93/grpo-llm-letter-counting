# Teaching an LLM to Count with GRPO

Can reinforcement learning teach a small instruction-tuned model to count the letters in a word by spelling it out first?

## Key findings

- Setup: Qwen2.5-3B-Instruct in 4-bit with a rank-64 LoRA adapter, trained with GRPO for 90 steps on one T4 GPU (about 21 minutes) over 401 prompts.
- The mean correct-answer reward (range -1 to 2) rose from 0.95 over the first 20 steps to 1.53 over the last 20. Total reward went from 2.66 to 5.09. In 28 of the 90 steps, all 16 completions in the batch were correct.
- Most of the gain came from keeping a running count: the counting reward rose from 0.91 to 1.92. Spelling improved from -0.64 to 0.16 but is still the weak point; one completion spelled "sphinx" as s-p-h-n-f-k.
- On "how many a's in idea", the base model answered 3 and the trained model answered 1, which is correct. Both still answered a general-knowledge question correctly, and KL divergence ended at 0.13, so the adapter stayed close to the base model.
- Limits: the correctness reward dipped from 1.81 (steps 61 to 75) to 1.48 (steps 76 to 90). Each step scores only 4 prompts, so this is most likely noise, but the logs cannot rule out a regression. I did not evaluate saved checkpoints on a fixed held-out word set.

## What I did

- Wrote five reward functions (line numbering, spelling, running count, output format, final answer) and checked each one on hand-built good and bad completions before training.
- Chose the LoRA rank and target modules, a 1e-5 learning rate, a weak KL penalty (beta 0.0001), batch size 16 with 4 generations per prompt, and checkpoints every 20 steps.
- Ran a 5-step trial to confirm the prompts and rewards, sized the full run from its timing, then trained for 90 steps.
- Analyzed the reward curves with 15-step windows and a 10-step rolling mean, broke the gain down by sub-reward, and compared the old and new models on the same prompts.

## Tools

Python, PyTorch, Unsloth, TRL (`GRPOTrainer`), vLLM, Hugging Face Datasets, pandas, matplotlib.

## Files

| File | What it is |
|---|---|
| `project/starter/gen_ai_fundamentals_project_starter.ipynb` | Executed notebook: reward functions, training runs with logs, plots, analysis and before/after comparison |
| `NOTICE.md` | Terms of use |
