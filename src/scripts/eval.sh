# 保持原脚本的基线实验设置；完整 RANA 使用 --config-name=rana_config。
python src/main.py --config-name=rana_baseline optim_para.weight_decay=5e-5 data_para.dataset_name='hatememes' data_para.missing_type='text' data_para.missing_rate=0.7 data_para.k=5 device='cuda:0'
