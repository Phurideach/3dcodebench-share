# Third-party material

- `prompts/text_to_3d_system_prompt.txt`, `multi_turn_feedback_template.txt`: from
  https://github.com/gaoypeng/3dcodebench (Apache-2.0, see `licenses/`). Changes: Blender 5.0 -> 5.3, scipy removed from allowed libraries.
- Benchmark task prompts and reference meshes are not included; they are downloaded from
  https://huggingface.co/datasets/YipengGao/3DCode.
- `prompts/blender_5_3_api_docs.json`, `blender_5_3_api_index.txt`: generated from the docstrings
  and type information of Blender 5.3.0 (https://www.blender.org).
