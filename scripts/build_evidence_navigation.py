"""Build a local audit index, not a submission or fabricated screenshot collection."""
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from html import escape
import json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evidence'

steps=[
('规则','01','先核对 IUSD 本届要求', [('IUSD 官方活动页','https://iusd.org/about/departments/education-services/academics/stem/science/science-programs-and-events'),('IUSD 2027 原规则','https://docs.google.com/document/d/1DXmZSxzeruVmIdwdIW4qSHUQzV0a1Feu_0LFUPWG6m8/preview'),('已存原文','source_documents/IUSD_2027_rules.txt')], '截规则标题、年份、第 7 条记录本照片要求、第 11–12 条外援与 AI 规定。Canvas 模板由老师提供。', '01_iusd_rules.png','现在阅读／核对'),
('规则','02','记录 AI 辅助与原始提示词', [('AI 范围事实表','04_AI辅助与过程真实性.md'),('ISEF 官方 AI 表','source_documents/ISEF_AI_use_table.pdf')], '保存本次真实聊天的提示词与相关输出；注明代码、选型、安装、运行、调试的具体辅助。正式文案需你自己写。', '02_ai_disclosure.png','自己填写与保存'),
('规则','03','确认下一阶段采集、设备测试的规则', [('OCSEF 官方登记与日程','https://ocsef.smapply.io/'),('2027 预审流程图','source_documents/OCSEF_2027_preapproval_flowchart.pdf'),('本届核对事项','05_本届规则入口与核对事项.md')], '截年份与适用事项；让老师确认是否涉及预审。不是要你现在报名、联系被试或做道路试用。', '03_rules_review.png','待老师／赛事确认'),
('资料','04','理解模型从哪里来', [('YOLO26 官方模型说明','https://docs.ultralytics.com/models/yolo26/'),('固定软件版本','https://github.com/ultralytics/ultralytics/tree/v8.4.210'),('YOLO26 论文页面','https://arxiv.org/abs/2606.03748')], '截页面标题、模型 n/s 规格与训练示例；亲自阅读后在记录本写自己的理解。预训练权重不是团队设计的新网络。', '04_yolo_source.png','官方来源'),
('资料','05','核对 YOLO 的许可', [('官方许可说明','https://www.ultralytics.com/license'),('使用版本的许可原文','source_documents/ultralytics_8.4.210_LICENSE.txt')], '截许可证标题及与你发布方式相关的段落；引用、许可、赛事允许是三件事。', '05_yolo_license.png','官方原文'),
('资料','06','核对数据与逐图来源', [('COCO 官方下载','https://cocodataset.org/#download'),('COCO 条款原文','https://raw.githubusercontent.com/cocodataset/cocodataset.github.io/master/dataset/termsofuse.htm'),('COCO 原论文','https://arxiv.org/abs/1405.0312'),('600 张原图与许可','600张图逐图来源.md'),('许可类别计数','image_license_summary.json')], '截数据年份、train/val、标注与图像权利的区别。对最终展示的少量照片逐一核实作者与许可；不要公开整份数据 ZIP。', '06_coco_and_image_rights.png','实际数据来源'),
('资料','07','核对训练工具安装依据', [('Python venv 文档','https://docs.python.org/3.12/library/venv.html'),('PyTorch 2.11 官方安装命令','https://pytorch.org/get-started/previous-versions/'),('OpenCV 视频教程','https://docs.opencv.org/4.12.0/dd/d43/tutorial_py_video_display.html')], '截文档标题与适用版本。首次 Python 实际来自 Codex 附带运行时，不要写成从 python.org 下载安装器。', '07_installation_sources.png','学习／复现依据'),
('资料','08','核对所有已安装依赖', [('49 包软件清单','软件完整清单.md'),('完整元数据','software_inventory.json'),('直接与间接来源登记','01_实际用到的来源链接.md')], '截图主软件版本；其余依赖以完整清单与许可档案附录保留。不是每个依赖都需要在海报写一整段介绍。', '08_software_inventory.png','实际本机清单'),
('资料','09','核对已有杆子分割模型', [('NVIDIA 模型页','https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024'),('官方类别配置','https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024/blob/21b3847fae21ddee674abd31129307b6a1235bd9/config.json'),('SegFormer 论文','https://arxiv.org/abs/2105.15203'),('研究／评估用途许可','source_documents/SegFormer_LICENSE.txt')], '截 pole 类别和实际 revision。它是已有模型的试用，不是团队自己训练的 SegFormer。', '09_pole_model_source.png','已下载并运行'),
('过程','10','记录首次搭建的真实范围', [('搭建过程事实','02_搭建过程事实.md'),('安装与环境脚本','../setup.ps1'),('当前训练入口源码','../roadguard.py')], '可以截源码与原聊天中的安装输出。最初没保存的截图只能复现，不倒填日期，不生成假的安装界面。', '10_setup_fact_record.png','事实／复现分开'),
('过程','11','复现当前 GPU 环境检查', [('启动环境检查','../08_留证_环境检查.cmd'),('已有环境检查 JSON','../verification/environment.json')], '到文件夹双击 08；用 Win+Shift+S 截真实终端中的 GPU 名称、CUDA available、反向传播通过。截图注明今天复现。', '11_environment_replay.png','可安全复现'),
('过程','12','复现数据格式与数量检查', [('启动数据检查','../09_留证_数据检查.cmd'),('数据处理源码','../prepare_coco.py'),('数据抽样清单','../datasets/traffic6/manifest.json'),('数据配置','../datasets/traffic6/data.yaml')], '双击 09；截 500 train、100 val、类别及检查结果。理解 COCO 原类别如何映射到这六类。', '12_dataset_check.png','可安全复现'),
('过程','13','查看实际训练标签图', [('21 轮任务的标签统计图','../runs/train/traffic6_50/labels.jpg'),('首批训练图','../runs/train/traffic6_50/train_batch0.jpg')], '这是程序从实际数据生成的图，不是屏幕截图，也不是团队自拍原图。公开使用照片时按逐图来源核对。', '13_labels_and_boxes.png','实际程序输出'),
('过程','14','记录真实训练配置', [('用户训练 args.yaml','../runs/train/traffic6_50/args.yaml'),('原始 21 轮结果 CSV','../runs/train/traffic6_50/results.csv')], '截 model、data、epochs、patience、batch、imgsz、seed。50 是上限，不是实际完成了 50 轮。', '14_training_configuration.png','原任务配置'),
('过程','15','保存原始训练完成截图', [('用户提供的原始截图','original_records/user_training_finished.png')], '保留原文件；截图实际显示 21 轮提前停止、最佳轮次、真实输出路径。不要修改为 50/50。', '15_user_original_training.png','已存在的原始截图'),
('过程','16','查看原任务的曲线和误检分布', [('实际 results.png','../runs/train/traffic6_50/results.png'),('实际混淆矩阵','../runs/train/traffic6_50/confusion_matrix.png'),('验证预测示例','../runs/train/traffic6_50/val_batch0_pred.jpg')], '自己阅读曲线、P/R 和类别混淆，在记录本解释你看到的现象。不要只选一张表现最好的演示图。', '16_original_curves.png','实际程序输出'),
('过程','17','复现当前已有的检测演示', [('运行现成检测演示','../03_查看现成模型示例.cmd'),('推理源码','../roadguard.py')], '到文件夹双击 03；这是现成权重。自己的训练权重需要 infer --model 指向对应 best.pt。截图注明正在用哪个模型。', '17_detection_demo.png','复现演示'),
('过程','18','复现杆子模型与分辨率对比', [('启动杆子分割演示','../06_查看现成杆子分割模型.cmd'),('分割源码','../pole_demo.py')], '双击 06；保存真实叠加图和运行报告。512 和 1024 的旧结果在 runs/pole 内，输出不同不等于已量化杆子召回率。', '18_pole_demo.png','已有／可复现'),
('比较','19','查看模型公平对照的原始数字', [('数值表与条件','../reports/模型对照数值.md'),('实际数据曲线图','../reports/training_comparison.png'),('原始比较 JSON','../reports/model_comparison.json'),('结果检查入口','../10_留证_结果记录.cmd')], '同一批图、同一六类、类别 ID 显式转换。COCO 图已被预训练使用，不能称为全新真实道路测试。', '19_model_comparison.png','本轮实际比较'),
('比较','20','核对参数调整和失败试验', [('较低学习率试验配置','../runs/train/traffic6_low_lr_pilot/args.yaml'),('其 CSV','../runs/train/traffic6_low_lr_pilot/results.csv'),('温和微调试验配置','../runs/train/traffic6_gentle_pilot/args.yaml'),('其 CSV','../runs/train/traffic6_gentle_pilot/results.csv')], '记录调了什么和没有调什么，包括实际 bias 预热学习率。保留变差的试验；正式解释由你完成。', '20_parameter_trials.png','实际试验'),
('比较','21','准备你自己的数据与评价', [('技术学习／操作指南','06_模型改进操作指南_学习用.md'),('类别与标注教程','../数据与标注指南.md')], '现在尚未自采或标注。先确认规则和成像条件，再由你撰写研究目标与计划，按录制场次保留独立测试数据。', '21_student_next_work.png','待学生决定与执行'),
('比较','22','保留文件一致性与原件', [('资产哈希','artifact_hashes.json'),('归档时间与范围','capture_manifest.json'),('官方原文下载清单','source_document_manifest.json')], '归档时间、版本和哈希用于追溯一致性，不会自动证明独立原创或首次创建时间。', '22_artifact_traceability.png','审计记录'),
]


steps.extend([
('改良','23','后台长训练、暂停与恢复验证', [('后台训练说明','../后台训练怎么用.md'),('真实暂停恢复测试','../verification/background_pause_resume_test.json'),('后台控制源码','../scripts/background_training.py')], '核对后台模式、每轮完整恢复点、重复启动保护与实际暂停恢复测试。不要把运行轮数当成效果提升。', '23_pause_resume.png','已实际实现与测试'),
('改良','24','D盘迁移及停止按钮修复', [('迁移与修复记录','../迁移与停止修复记录.md'),('复制校验清单','migration_copy_verification.json'),('释放空间原始数值','migration_space_result.json'),('真实停止输出','stop_button_after_migration.log')], '核对文件内容校验、C盘兼容链接、D盘恢复训练并在392轮保存停止。原始记录均保留。', '24_migration_stop_fix.png','已实际执行'),
('改良','25','635轮旧任务的归档与改良原因', [('归档目录映射','previous_training_control_archive.json'),('旧任务原始CSV','../runs/train/traffic6_s960_background/results.csv'),('停止旧任务输出','pause_for_randomized_dataset.log')], '旧任务已保存到635轮，最佳权重与恢复点留存。观察训练损失和验证成绩的不同走势，学生自己解释现象。', '25_old_run_archive.png','旧任务原件'),
('改良','26','5000张随机标注训练图及来源', [('改良技术说明','../随机图片训练更新说明.md'),('随机抽样清单','../datasets/traffic6_random5000_v1/manifest.json'),('5500图逐图来源','../datasets/traffic6_random5000_v1/image_sources.jsonl'),('许可元数据汇总','../datasets/traffic6_random5000_v1/license_summary.json'),('数据准备原始日志','randomized_data_preparation_20261116.log')], '核对5000训练、300验证、200测试，抽样种子20261116、原600图ID排除、无目标负样本和许可筛选。图片来源与许可不等于已完成摄影作者署名核查。', '26_randomized_dataset.png','已下载并转换'),
('改良','27','新数据完整性与新验证集基线', [('完整性检查','../datasets/traffic6_random5000_v1/integrity_check.json'),('新验证集基线原始输出','randomized_baseline_20261116.log'),('评估源码','../scripts/evaluate_randomized_baseline.py')], '检查六类标注、负样本、重复图和分割。新验证集只用于选择起点，保留测试图没有被用于模型性能调参。不同验证集的分数不能直接混作进步。', '27_new_data_baseline.png','实际检查／评估'),
('改良','28','新任务配置与持续训练记录', [('新训练配置','../runs/train/traffic6_random5000_s960_v1/args.yaml'),('当前任务状态','../control/background_training/state.json'),('实际持续日志','../control/background_training/console.log'),('新任务输出目录','../runs/train/traffic6_random5000_s960_v1/'),('追加操作记录','operations.jsonl')], '新任务轮数从1计数，使用旧最佳s作为起点、960输入、batch2和较小学习率。以实时状态为准，未来截图只截实际发生的内容。', '28_randomized_training.png','持续生成中')
])

steps.append(('改良','29','训练进步对照与原始日志', [('简洁进步对照','训练进步对照.md'),('全部曲线和日志索引','训练曲线日志索引.md'),('作图与快照源码','../scripts/training_curve_diary.py')], '每次检查独立保存真实CSV、配置、状态、基线与未平滑曲线。旧图不覆盖；这是AI辅助技术日志，不替代学生本人实验记录。', '29_training_curve_diary.png','持续追加的真实数据日志'))

style='''body{margin:0;background:#f1f5f9;color:#172b4d;font-family:"Microsoft YaHei",system-ui,sans-serif;line-height:1.7}header,main,footer{max-width:1100px;margin:auto;padding:24px}header{background:#102c48;color:white;max-width:none;padding:28px max(24px,calc((100vw - 1100px)/2))}h1{font-size:28px;margin:0}h2{margin-top:36px}p{margin:8px 0}.notice{background:#fff5db;border-left:5px solid #d69b18;padding:16px;margin:20px 0;border-radius:8px}article{background:white;border:1px solid #dbe3ec;border-radius:12px;margin:15px 0;padding:22px;break-inside:avoid}.tag{font-size:13px;color:#53718c}.number{display:inline-block;background:#e2effc;color:#13466f;padding:3px 9px;border-radius:5px;margin-right:8px}.links{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0}.links a{border:1px solid #b5cddd;background:#f5faff;padding:6px 12px;border-radius:7px;text-decoration:none}a{color:#075895}header a{color:#c8eaff}code{background:#edf1f5;padding:2px 6px;word-break:break-all}summary{cursor:pointer;font-weight:bold}img{max-width:100%;margin-top:12px;border:1px solid #ddd}small{color:#59738b}.check{display:block;margin-top:12px;font-size:14px;color:#3e6260}input{margin-right:8px}nav a{margin-right:20px}footer{font-size:13px;color:#59738b}@media print{body{background:white}.links a{border:0;padding:0}header{color:#111;background:white}article{box-shadow:none}}'''
parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>道路识别工程 · 截图留证导航</title><style>'+style+'</style>',
 '<header><h1>道路识别工程 · 截图留证导航</h1><p>按顺序打开原始页面和实际文件，自己截图、阅读、记录。这里是技术审计导航，不是可以直接提交的参赛文案。</p></header><main>',
 '<div class="notice"><strong>先看这三点</strong><p>① 正式文字与实验记录由你自己完成；保留 AI 辅助与 prompts。② 旧步骤没有截图时标注“复现”，不补造过去的证据。③ COCO 照片、标注、软件、模型各有许可，列出来源不等于已完成授权。</p><p>本届 IUSD 规则要求 5 张 Lab Notebook 关键页照片；请按老师的 Canvas 模板准备。</p></div>',
 '<p><strong>怎么截图：</strong>点击下面的蓝色链接 → 在浏览器或程序窗口打开真实内容 → 按 <code>Win + Shift + S</code> → 保存到本目录的 <code>screenshots</code> 文件夹。网页图尽量包含网址、标题与日期；程序图保留命令、参数和输出。</p>',
 '<p>带 .cmd 的链接：如果浏览器仅显示文件或询问下载，回到 Windows 文件资源管理器双击同名文件。它们在 <code>outputs\\road_guard</code> 内。</p><nav>']
for group in ['规则','资料','过程','比较','改良']:parts.append(f'<a href="#{group}">{group}</a>')
parts.append('</nav>')
reportfile=ROOT/'reports/model_comparison.json'
if reportfile.exists():
    report=json.loads(reportfile.read_text(encoding='utf-8'))
    parts.append('<h2>初始阶段对照：640输入、旧100张验证图</h2><article><p>这些是实际程序输出。解释需由学生完成；不代表真实道路效果。</p><table style="width:100%;text-align:left"><tr><th>任务</th><th>mAP@0.5</th><th>mAP@0.5:0.95</th></tr>')
    for m in report['models']:
        v=m['metrics'];parts.append(f'<tr><td>{escape(m["name"])}</td><td>{v["metrics/mAP50(B)"]:.4f}</td><td>{v["metrics/mAP50-95(B)"]:.4f}</td></tr>')
    parts.append('</table><p><a href="../reports/模型对照数值.md">查看协议和数值说明</a></p><img alt="由实际训练数据生成的曲线；不是截图" src="../reports/training_comparison.png"></article>')
current=None
for group,num,title,links,what,filename,status in steps:
    if group!=current:parts.append(f'<h2 id="{group}">{group}</h2>');current=group
    parts.append(f'<article id="step{num}"><div class="tag">{escape(status)}</div><h3><span class="number">{num}</span>{escape(title)}</h3><div class="links">')
    for label,url in links:parts.append(f'<a href="{escape(url,quote=True)}" target="_blank" rel="noopener">{escape(label)}</a>')
    parts.append(f'</div><p>{escape(what)}</p><p><small>建议截图文件名：<code>{filename}</code></small></p><label class="check"><input type="checkbox" data-id="{num}">我已亲自核对并保存所需证据</label></article>')
parts.append('<h2>已有的真实训练截图</h2><details><summary>展开用户提供的原始截图</summary><img alt="用户真实训练完成截图" src="original_records/user_training_finished.png"></details>')
parts.append('</main><footer>导航由 AI 辅助工具生成，内容依据实际文件与链接。更新：'+datetime.now(ZoneInfo('America/Tijuana')).isoformat(timespec='seconds')+'。勾选状态只保存在当前浏览器中，不表示已取得赛事或权利人的批准。</footer><script>document.querySelectorAll("input[data-id]").forEach(e=>{try{e.checked=localStorage.getItem("roadguard-evidence-"+e.dataset.id)==="1";e.onchange=()=>localStorage.setItem("roadguard-evidence-"+e.dataset.id,e.checked?"1":"0")}catch{}})</script></html>')
(OUT/'00_截图导航.html').write_text('\n'.join(parts),encoding='utf-8')
md=['# 逐项截图清单','', '网页版请打开 `00_截图导航.html`。这份清单是技术导航，不是参赛文案。','']
for group,num,title,links,what,filename,status in steps:
    md.extend([f'## {num} {title}（{status}）','',what,'', '；'.join(f'[{name}]({url})' for name,url in links),'',f'保存截图：`screenshots/{filename}`',''])
(OUT/'00_逐项截图清单.md').write_text('\n'.join(md),encoding='utf-8')
print(f'Built {len(steps)}-step evidence navigation')
