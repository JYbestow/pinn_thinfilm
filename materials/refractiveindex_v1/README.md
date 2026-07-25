# refractiveindex_v1 统一材料快照

本目录由 `src/export_refractiveindex_material_snapshot.py` 从本地
refractiveindex.info 数据库快照导出。具体来源页、有效波段、网格和文件哈希见
`material_manifest.json`。

- 后续 20 层实验统一使用 `SiO2_Malitson.txt`、`TiO2_Devore_o.txt` 和
  `Si_Green_2008.txt`，波段为 430–900 nm、1024 点。
- 论文复现使用 `Si3N4_Luke.txt`、`aSi_Franta.txt`、`Cu_Johnson.txt`；它们是
  在未提供实际沉积工艺与椭偏数据前的可追溯候选，不应表述为原试样的严格材料复现。
- 本目录不覆盖根目录的旧材料表。旧 Stage 的光谱和 checkpoint 依赖旧表；要做统一
  来源比较，必须在新的结果目录用本目录重新生成数据并重新训练、重新评估。
