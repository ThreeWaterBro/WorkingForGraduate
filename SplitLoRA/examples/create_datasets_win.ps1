# SplitLoRA/examples/create_datasets.ps1
# Windows PowerShell 版本的数据集生成脚本

Write-Host "========== 开始生成数据集 ==========" -ForegroundColor Green

# 切换到脚本目录
Set-Location -Path (Split-Path -Parent $MyInvocation.MyCommand.Path)

# ========== E2E 数据集 ==========
Write-Host "`n[1/3] 处理 E2E 数据集..." -ForegroundColor Cyan

$e2e_path = "data/e2e"

# 格式转换（如果需要）
# python src/format_converting_e2e.py $e2e_path/train.txt $e2e_path/train_formatted.jsonl
# python src/format_converting_e2e.py $e2e_path/test.txt $e2e_path/test_formatted.jsonl
# python src/format_converting_e2e.py $e2e_path/valid.txt $e2e_path/valid_formatted.jsonl

# 编码
Write-Host "  - 编码训练集..." -ForegroundColor Yellow
python src/gpt2_encode.py --vocab vocab --input $e2e_path/train_formatted.jsonl --output $e2e_path/train.jsonl --add_bos --add_eos

Write-Host "  - 编码测试集..." -ForegroundColor Yellow
python src/gpt2_encode.py --vocab vocab --input $e2e_path/test_formatted.jsonl --output $e2e_path/test.jsonl --add_bos --add_eos

Write-Host "  - 编码验证集..." -ForegroundColor Yellow
python src/gpt2_encode.py --vocab vocab --input $e2e_path/valid_formatted.jsonl --output $e2e_path/valid.jsonl --add_bos --add_eos

# ========== WebNLG 数据集 ==========
Write-Host "`n[2/3] 处理 WebNLG 数据集..." -ForegroundColor Cyan

$webnlg_path = "data/webnlg_challenge_2017"

# 编码
Write-Host "  - 编码训练集..." -ForegroundColor Yellow
python src/gpt2_encode.py --vocab vocab --input $webnlg_path/train_formatted.jsonl --output $webnlg_path/train.jsonl --add_bos --add_eos

Write-Host "  - 编码测试集..." -ForegroundColor Yellow
python src/gpt2_encode.py --vocab vocab --input $webnlg_path/test_formatted.jsonl --output $webnlg_path/test.jsonl --add_bos --add_eos

Write-Host "  - 编码验证集..." -ForegroundColor Yellow
python src/gpt2_encode.py --vocab vocab --input $webnlg_path/valid_formatted.jsonl --output $webnlg_path/valid.jsonl --add_bos --add_eos

# ========== DART 数据集 ==========
Write-Host "`n[3/3] 处理 DART 数据集..." -ForegroundColor Cyan

$dart_path = "data/dart"

# 编码
Write-Host "  - 编码训练集..." -ForegroundColor Yellow
python src/gpt2_encode.py --vocab vocab --input $dart_path/train_formatted.jsonl --output $dart_path/train.jsonl --add_bos --add_eos

Write-Host "  - 编码测试集..." -ForegroundColor Yellow
python src/gpt2_encode.py --vocab vocab --input $dart_path/test_formatted.jsonl --output $dart_path/test.jsonl --add_bos --add_eos

Write-Host "  - 编码验证集..." -ForegroundColor Yellow
python src/gpt2_encode.py --vocab vocab --input $dart_path/valid_formatted.jsonl --output $dart_path/valid.jsonl --add_bos --add_eos

Write-Host "`n========== 数据集生成完成！ ==========" -ForegroundColor Green