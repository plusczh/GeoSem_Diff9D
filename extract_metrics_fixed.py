#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
from pathlib import Path
import pandas as pd
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter


def format_worksheet(ws, is_overall=False):
    """美化工作表格式"""
    # 定义样式
    header_font = Font(name='Arial', size=11, bold=True, color='FFFFFF')
    header_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
    header_alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    
    cell_font = Font(name='Arial', size=10)
    cell_alignment = Alignment(horizontal='center', vertical='center')
    model_alignment = Alignment(horizontal='left', vertical='center')
    
    thin_border = Border(
        left=Side(style='thin', color='D0D0D0'),
        right=Side(style='thin', color='D0D0D0'),
        top=Side(style='thin', color='D0D0D0'),
        bottom=Side(style='thin', color='D0D0D0')
    )
    
    # 格式化表头
    for cell in ws[1]:
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
        cell.border = thin_border
    
    # 格式化数据单元格
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=ws.max_column):
        for idx, cell in enumerate(row):
            cell.font = cell_font
            cell.border = thin_border
            # Model列左对齐，其他列居中
            if idx == 0:
                cell.alignment = model_alignment
            else:
                cell.alignment = cell_alignment
                # 数字格式化为两位小数
                if cell.value and isinstance(cell.value, (int, float)):
                    cell.number_format = '0.00'
    
    # 自动调整列宽
    for column in ws.columns:
        max_length = 0
        column_letter = get_column_letter(column[0].column)
        
        for cell in column:
            try:
                if cell.value:
                    # 计算内容长度
                    cell_value = str(cell.value)
                    # 对于中文和英文混合，粗略估计宽度
                    length = len(cell_value)
                    # 如果是表头，增加一些额外空间
                    if cell.row == 1:
                        length = max(length, 12)
                    max_length = max(max_length, length)
            except:
                pass
        
        # 设置列宽（加一些padding）
        adjusted_width = min(max_length + 2, 50)  # 最大宽度限制为50
        ws.column_dimensions[column_letter].width = adjusted_width
    
    # 冻结首行
    ws.freeze_panes = 'A2'
    
    # 设置行高
    ws.row_dimensions[1].height = 30


def parse_log_file_fixed(log_path):
    """修复后的日志解析函数 - 只提取整体指标，不会误把类别指标当作整体指标"""
    if not os.path.exists(log_path):
        return None
    
    with open(log_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    test_results = []
    i = 0
    
    while i < len(lines):
        line = lines[i]
        
        # 检测整体测试结果的开始 - 必须后面紧跟着 "####### Per Class result"
        if '3D IoU at 25:' in line:
            # 向后查找，看是否在接下来的15行内有 "####### Per Class result"
            has_per_class_marker = False
            per_class_line = -1
            
            for j in range(i+1, min(i+20, len(lines))):
                if '####### Per Class result' in lines[j]:
                    has_per_class_marker = True
                    per_class_line = j
                    break
                # 如果遇到下一个 Epoch 或者另一个测试结果，说明不是完整的测试结果
                if 'Epoch' in lines[j] and 'train_time' in lines[j]:
                    break
            
            # 只有找到 Per Class result 标记，才认为这是一个完整的测试结果
            if has_per_class_marker:
                result = {'overall': {}, 'per_class': {}}
                
                # 提取整体指标（从当前行到 Per Class result 之间）
                for j in range(i, per_class_line):
                    l = lines[j].strip()
                    
                    # 提取指标值
                    if match := re.search(r'3D IoU at 25:\s*(\d+\.?\d*)', l):
                        result['overall']['3D IoU at 25'] = float(match.group(1))
                    elif match := re.search(r'3D IoU at 50:\s*(\d+\.?\d*)', l):
                        result['overall']['3D IoU at 50'] = float(match.group(1))
                    elif match := re.search(r'3D IoU at 75:\s*(\d+\.?\d*)', l):
                        result['overall']['3D IoU at 75'] = float(match.group(1))
                    elif match := re.search(r'5 degree, 2cm:\s*(\d+\.?\d*)', l):
                        result['overall']['5 degree, 2cm'] = float(match.group(1))
                    elif match := re.search(r'5 degree, 5cm:\s*(\d+\.?\d*)', l):
                        result['overall']['5 degree, 5cm'] = float(match.group(1))
                    elif match := re.search(r'10 degree, 2cm:\s*(\d+\.?\d*)', l):
                        result['overall']['10 degree, 2cm'] = float(match.group(1))
                    elif match := re.search(r'10 degree, 5cm:\s*(\d+\.?\d*)', l):
                        result['overall']['10 degree, 5cm'] = float(match.group(1))
                    elif match := re.search(r'10 degree, 10cm:\s*(\d+\.?\d*)', l):
                        result['overall']['10 degree, 10cm'] = float(match.group(1))
                    elif match := re.search(r'- 10 degree:\s*(\d+\.?\d*)$', l):
                        result['overall']['10 degree'] = float(match.group(1))
                    elif match := re.search(r'- 10 cm:\s*(\d+\.?\d*)$', l):
                        result['overall']['10 cm'] = float(match.group(1))
                
                # 提取Per Class结果
                categories = ['bottle', 'bowl', 'camera', 'can', 'laptop', 'mug']
                for cat in categories:
                    cat_start = -1
                    # 从 Per Class result 标记之后开始查找类别
                    for j in range(per_class_line, min(per_class_line+200, len(lines))):
                        if f'category {cat}' in lines[j]:
                            cat_start = j + 2  # 跳过category和mAP行
                            break
                    
                    if cat_start > 0:
                        cat_metrics = {}
                        for j in range(cat_start, min(cat_start+15, len(lines))):
                            l = lines[j].strip()
                            # 遇到下一个类别就停止
                            if 'category' in l:
                                break
                            
                            if match := re.search(r'3D IoU at 25:\s*(\d+\.?\d*)', l):
                                cat_metrics['3D IoU at 25'] = float(match.group(1))
                            elif match := re.search(r'3D IoU at 50:\s*(\d+\.?\d*)', l):
                                cat_metrics['3D IoU at 50'] = float(match.group(1))
                            elif match := re.search(r'3D IoU at 75:\s*(\d+\.?\d*)', l):
                                cat_metrics['3D IoU at 75'] = float(match.group(1))
                            elif match := re.search(r'5 degree, 2cm:\s*(\d+\.?\d*)', l):
                                cat_metrics['5 degree, 2cm'] = float(match.group(1))
                            elif match := re.search(r'5 degree, 5cm:\s*(\d+\.?\d*)', l):
                                cat_metrics['5 degree, 5cm'] = float(match.group(1))
                            elif match := re.search(r'10 degree, 2cm:\s*(\d+\.?\d*)', l):
                                cat_metrics['10 degree, 2cm'] = float(match.group(1))
                            elif match := re.search(r'10 degree, 5cm:\s*(\d+\.?\d*)', l):
                                cat_metrics['10 degree, 5cm'] = float(match.group(1))
                            elif match := re.search(r'10 degree, 10cm:\s*(\d+\.?\d*)', l):
                                cat_metrics['10 degree, 10cm'] = float(match.group(1))
                            elif match := re.search(r'- 10 degree:\s*(\d+\.?\d*)$', l):
                                cat_metrics['10 degree'] = float(match.group(1))
                            elif match := re.search(r'- 10cm:\s*(\d+\.?\d*)$', l):
                                cat_metrics['10 cm'] = float(match.group(1))
                        
                        if cat_metrics:
                            result['per_class'][cat] = cat_metrics
                
                # 只有当整体指标不为空时才添加
                if result['overall']:
                    test_results.append(result)
                    # 跳过这个测试结果的所有内容
                    i = per_class_line + 150
                else:
                    i += 1
            else:
                i += 1
        else:
            i += 1
    
    return test_results


def select_best_result(test_results):
    """从多个测试结果中选择10 degree, 10cm指标最高的"""
    if not test_results:
        return None
    
    best_result = None
    best_score = -1
    
    for result in test_results:
        score = result['overall'].get('10 degree, 10cm', 0)
        if score > best_score:
            best_score = score
            best_result = result
    
    return best_result


def main():
    log_dir = Path('/mnt/Member_dir/chenZhengHao/repo/poc/pose_9d/MonoDiff9D/log1')
    
    # 收集所有模型的数据
    all_data = []
    
    # 遍历所有子目录
    for model_dir in sorted(log_dir.iterdir()):
        if not model_dir.is_dir():
            continue
            
        model_name = model_dir.name
        log_file = model_dir / 'training_logger.log'
        
        print(f"处理模型: {model_name}")
        
        if not log_file.exists():
            print(f"  跳过: 未找到 training_logger.log")
            continue
        
        try:
            # 解析日志文件
            test_results = parse_log_file_fixed(log_file)
            
            if not test_results:
                print(f"  跳过: 未找到测试结果")
                continue
            
            print(f"  找到 {len(test_results)} 个测试结果")
            
            # 选择最佳结果
            best_result = select_best_result(test_results)
            
            if best_result:
                print(f"  最佳 10 degree, 10cm: {best_result['overall'].get('10 degree, 10cm', 0):.2f}")
                
                # 构建数据行
                row = {'Model': model_name}
                
                # 只保留关键指标
                key_metrics = ['3D IoU at 50', '3D IoU at 75', '10 degree, 10cm', '10 degree', '10 cm']
                
                # 添加整体指标
                for metric in key_metrics:
                    row[metric] = best_result['overall'].get(metric, 0)
                
                # 添加每个类别的指标
                categories = ['bottle', 'bowl', 'camera', 'can', 'laptop', 'mug']
                for category in categories:
                    if category in best_result['per_class']:
                        cat_metrics = best_result['per_class'][category]
                        for metric in key_metrics:
                            row[f'{category}_{metric}'] = cat_metrics.get(metric, 0)
                    else:
                        # 如果没有该类别数据，填充0
                        for metric in key_metrics:
                            row[f'{category}_{metric}'] = 0
                
                all_data.append(row)
        except Exception as e:
            print(f"  错误: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 创建DataFrame
    df = pd.DataFrame(all_data)
    
    # 只保留关键指标
    key_metrics = ['3D IoU at 50', '3D IoU at 75', '10 degree, 10cm', '10 degree', '10 cm']
    
    # 调整列顺序
    overall_cols = ['Model'] + key_metrics
    
    per_class_cols = []
    categories = ['bottle', 'bowl', 'camera', 'can', 'laptop', 'mug']
    for category in categories:
        for metric in key_metrics:
            per_class_cols.append(f'{category}_{metric}')
    
    all_cols = overall_cols + per_class_cols
    existing_cols = [col for col in all_cols if col in df.columns]
    df = df[existing_cols]
    
    # 保存到Excel
    output_file = log_dir.parent / 'model_metrics_summary.xlsx'
    
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        # 保存整体指标
        df_overall = df[overall_cols]
        df_overall.to_excel(writer, sheet_name='Overall Metrics', index=False)
        
        # 为每个类别创建单独的sheet
        for category in categories:
            cat_cols = ['Model'] + [col for col in df.columns if col.startswith(f'{category}_')]
            if len(cat_cols) > 1:
                df_cat = df[cat_cols].copy()
                # 重命名列，去掉类别前缀
                df_cat.columns = ['Model'] + [col.replace(f'{category}_', '') for col in cat_cols[1:]]
                df_cat.to_excel(writer, sheet_name=f'{category.capitalize()}', index=False)
        
        # 美化所有工作表
        for sheet_name in writer.sheets:
            ws = writer.sheets[sheet_name]
            is_overall = (sheet_name == 'Overall Metrics')
            format_worksheet(ws, is_overall)
    
    print(f"\n完成！已保存 {len(df)} 个模型的指标到: {output_file}")
    print(f"\n排名前10的模型 (按 10 degree, 10cm):")
    df_sorted = df_overall.sort_values('10 degree, 10cm', ascending=False)
    for idx, (i, row) in enumerate(df_sorted.head(10).iterrows(), 1):
        print(f"{idx:2d}. {row['Model']:50s} {row['10 degree, 10cm']:6.2f}")


if __name__ == '__main__':
    main()

