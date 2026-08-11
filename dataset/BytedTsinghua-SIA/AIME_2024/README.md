---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- math
pretty_name: AIME 2024
size_categories:
- n<1K
---

> [!NOTE]
> 数据文件(`*.parquet`)未包含在本仓库中,请从 Hugging Face 获取:
> https://huggingface.co/datasets/BytedTsinghua-SIA/AIME_2024
>
> ```bash
> huggingface-cli download --repo-type dataset BytedTsinghua-SIA/AIME_2024 --local-dir dataset/BytedTsinghua-SIA/AIME_2024
> ```

> [!IMPORTANT]
> **Why this dataset is duplicated:**
> This dataset actually repeats the AIME 2024 dataset for 32 times to help calculate metrics like Best-of-32.
>
> **How we are trying to fix:**
> verl is supporting specifying sampling times for validation and we will fix it asap.