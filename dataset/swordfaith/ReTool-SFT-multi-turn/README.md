---
license: apache-2.0
pretty_name: ReTool-SFT-multi-turn
---

> [!NOTE]
> 数据文件(`*.parquet`)未包含在本仓库中,请从 Hugging Face 获取:
> https://huggingface.co/datasets/swordfaith/ReTool-SFT-multi-turn
>
> ```bash
> huggingface-cli download --repo-type dataset swordfaith/ReTool-SFT-multi-turn --local-dir dataset/swordfaith/ReTool-SFT-multi-turn
> ```

# ReTool-SFT-multi-turn: Cold-start Multi-turn SFT Data for Tool Use

framework release blog: https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/rlhf/verl/multi-turn/verl-multiturn-rollout-Release.md

This dataset contains ReTool-like cold-start multi-turn supervised fine-tuning (SFT) data specifically designed for training language models in strategic tool use. It serves as the cold-start training data for the verl-SGLang multi-turn framework, enabling models to learn effective tool utilization strategies through multi-turn interactions.

The multi-turn format allows models to develop more sophisticated reasoning patterns when using computational tools, building upon the success of the original ReTool framework. By structuring the learning process across multiple interaction turns, models can better understand when and how to leverage external tools during complex reasoning tasks.

## Original Dataset

This dataset is derived from the ReTool-SFT dataset, which serves as the foundation for the ReTool project. The original ReTool approach achieved accuracy of 67.0% on AIME 2024 and 49.3% on AIME 2025 using the Qwen2.5-32B-Instruct model, demonstrating the effectiveness of tool-augmented learning approaches.

- Original Dataset: https://huggingface.co/datasets/JoeYing/ReTool-SFT
- Original Project Page: https://retool-rl.github.io/
