from __future__ import annotations

from collections import defaultdict
from typing import Any


PUBLIC_RESOURCES: list[dict[str, str]] = [
    {
        "category": "单细胞 RNA-seq 细胞注释",
        "name": "CellMarker 2.0",
        "scope": "人和小鼠组织细胞类型 marker",
        "url": "http://bio-bigdata.hrbmu.edu.cn/CellMarker/CellMarker_download.html",
        "usage": "当前 RNA 模块已把它作为 cluster marker 共识注释来源之一。",
    },
    {
        "category": "单细胞 RNA-seq 细胞注释",
        "name": "PanglaoDB Markers",
        "scope": "单细胞 marker 基因与物种/组织背景",
        "url": "https://panglaodb.se/markers.html",
        "usage": "当前 RNA 模块已把它作为 marker 候选库，与 CellMarker 2.0 共同投票。",
    },
    {
        "category": "单细胞 RNA-seq 细胞注释",
        "name": "CellTypist",
        "scope": "预训练免疫细胞等参考模型",
        "url": "https://celltypist.readthedocs.io/",
        "usage": "当前 RNA 模块可选调用 CellTypist 作为模型型注释证据。",
    },
    {
        "category": "单细胞 RNA-seq 细胞注释",
        "name": "Azimuth References",
        "scope": "Seurat/Azimuth 参考映射资源",
        "url": "https://azimuth.hubmapconsortium.org/references/",
        "usage": "作为后续扩展参考映射、组织特异性注释和结果复核的推荐来源。",
    },
    {
        "category": "单细胞 RNA-seq 细胞注释",
        "name": "CELLxGENE Census",
        "scope": "大规模标准化单细胞参考数据",
        "url": "https://chanzuckerberg.github.io/cellxgene-census/",
        "usage": "适合后续扩展为跨组织 reference mapping 和训练自定义分类器。",
    },
    {
        "category": "单细胞 RNA-seq 细胞注释",
        "name": "Human Cell Atlas Data Portal",
        "scope": "人类细胞图谱公共数据",
        "url": "https://data.humancellatlas.org/",
        "usage": "适合作为高质量组织参考数据和论文结果复核来源。",
    },
    {
        "category": "单细胞 RNA-seq 细胞注释",
        "name": "Cell Ontology",
        "scope": "标准细胞类型本体",
        "url": "https://obophenotype.github.io/cell-ontology/",
        "usage": "用于统一细胞类型命名，减少同义词造成的注释混乱。",
    },
    {
        "category": "模式生物与跨物种注释",
        "name": "ZFIN",
        "scope": "斑马鱼基因、表达、突变体和模式生物注释",
        "url": "https://zfin.org/",
        "usage": "适合斑马鱼数据的基因命名、组织背景和生物学解释复核。",
    },
    {
        "category": "模式生物与跨物种注释",
        "name": "Ensembl",
        "scope": "多物种基因组、同源基因和基因 ID 转换",
        "url": "https://www.ensembl.org/",
        "usage": "适合把斑马鱼、小鼠、人等物种之间的基因名和同源关系接起来。",
    },
    {
        "category": "模式生物与跨物种注释",
        "name": "MGI",
        "scope": "小鼠基因、表型和疾病模型注释",
        "url": "https://www.informatics.jax.org/",
        "usage": "适合小鼠单细胞结果的基因名、表型和模型背景复核。",
    },
    {
        "category": "模式生物与跨物种注释",
        "name": "Rat Genome Database",
        "scope": "大鼠基因组、疾病和功能注释",
        "url": "https://rgd.mcw.edu/",
        "usage": "适合大鼠数据的基因和疾病相关背景查询。",
    },
    {
        "category": "模式生物与跨物种注释",
        "name": "Xenbase",
        "scope": "非洲爪蟾基因、发育和表达资源",
        "url": "https://www.xenbase.org/",
        "usage": "适合非洲爪蟾发育和组织数据的生物学解释复核。",
    },
    {
        "category": "模式生物与跨物种注释",
        "name": "FlyBase",
        "scope": "果蝇基因、遗传和功能注释",
        "url": "https://flybase.org/",
        "usage": "适合果蝇单细胞或组织表达数据的基因功能查询。",
    },
    {
        "category": "模式生物与跨物种注释",
        "name": "WormBase",
        "scope": "线虫基因组、基因和表型注释",
        "url": "https://wormbase.org/",
        "usage": "适合线虫数据的基因功能和表型背景复核。",
    },
    {
        "category": "蛋白质组与功能注释",
        "name": "UniProt",
        "scope": "蛋白功能、名称、基因映射和注释",
        "url": "https://www.uniprot.org/",
        "usage": "适合把差异蛋白表转换为可读功能解释和标准蛋白信息。",
    },
    {
        "category": "蛋白质组与功能注释",
        "name": "Human Protein Atlas",
        "scope": "组织、细胞、亚细胞定位与病理蛋白表达",
        "url": "https://www.proteinatlas.org/",
        "usage": "适合解释蛋白表达来源、组织特异性和论文图注背景。",
    },
    {
        "category": "蛋白质组与功能注释",
        "name": "Gene Ontology",
        "scope": "生物过程、分子功能、细胞组分",
        "url": "https://geneontology.org/",
        "usage": "适合后续扩展 GO 富集分析和功能解释报告。",
    },
    {
        "category": "蛋白质组与功能注释",
        "name": "Reactome",
        "scope": "人工整理的通路数据库",
        "url": "https://reactome.org/",
        "usage": "适合差异基因/蛋白通路解释和机制假设生成。",
    },
    {
        "category": "蛋白质组与功能注释",
        "name": "KEGG",
        "scope": "通路、代谢与疾病知识库",
        "url": "https://www.genome.jp/kegg/",
        "usage": "适合通路层面的机制解释，正式发表前需注意授权和引用规则。",
    },
    {
        "category": "荧光图像与形态学注释",
        "name": "Cellpose",
        "scope": "通用细胞/细胞核分割模型",
        "url": "https://github.com/MouseLand/cellpose",
        "usage": "适合后续把当前 Otsu+Watershed 分割升级为深度学习分割。",
    },
    {
        "category": "荧光图像与形态学注释",
        "name": "StarDist",
        "scope": "星凸形细胞核/细胞分割",
        "url": "https://github.com/stardist/stardist",
        "usage": "适合细胞核边界清楚、相互贴近的荧光图像。",
    },
    {
        "category": "荧光图像与形态学注释",
        "name": "DeepCell",
        "scope": "显微图像细胞分割与表型分析",
        "url": "https://github.com/vanvalenlab/deepcell-tf",
        "usage": "适合后续加入更强的组织/细胞分割模型。",
    },
    {
        "category": "荧光图像与形态学注释",
        "name": "CellProfiler",
        "scope": "经典高内涵图像分析流程",
        "url": "https://github.com/CellProfiler/CellProfiler",
        "usage": "适合把本网站形态特征扩展为更完整的高内涵特征集。",
    },
    {
        "category": "荧光图像与形态学注释",
        "name": "pycytominer",
        "scope": "Cell Painting/形态组学特征标准化和表型聚类",
        "url": "https://github.com/cytomining/pycytominer",
        "usage": "适合后续做批次校正、特征选择和形态表型画像。",
    },
    {
        "category": "荧光图像与形态学注释",
        "name": "Broad Bioimage Benchmark Collection",
        "scope": "公开显微图像基准数据集",
        "url": "https://bbbc.broadinstitute.org/",
        "usage": "适合测试图像分割、聚类和形态注释算法的鲁棒性。",
    },
    {
        "category": "荧光图像与形态学注释",
        "name": "Image Data Resource",
        "scope": "公开生物显微图像和元数据",
        "url": "https://idr.openmicroscopy.org/",
        "usage": "适合作为形态学图像分析的公共参考数据来源。",
    },
    {
        "category": "荧光图像与形态学注释",
        "name": "OME-TIFF / OME-NGFF",
        "scope": "显微图像和多维图像数据标准",
        "url": "https://www.openmicroscopy.org/ome-files/",
        "usage": "适合规范多通道、多视野和大图像数据的上传与解析。",
    },
]


def resources_by_category() -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for item in PUBLIC_RESOURCES:
        grouped[item["category"]].append(item)
    return dict(grouped)


def resource_summary() -> dict[str, Any]:
    grouped = resources_by_category()
    return {
        "total": len(PUBLIC_RESOURCES),
        "categories": [{"name": name, "count": len(items)} for name, items in grouped.items()],
    }
