# data_merger_and_cleaner.py
"""
合并多个CSV数据源并生成AI分析数据包
功能：
1. 合并多个CSV文件
2. 统一清洗和去重
3. 生成结构化数据包
4. 输出AI分析提示词
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
import json
import re

def load_multiple_csvs(file_list):
    """加载多个CSV文件"""
    print("=" * 60)
    print("第一步：加载数据源")
    print("=" * 60)
    
    all_dataframes = []
    
    for i, file in enumerate(file_list, 1):
        if os.path.exists(file):
            try:
                df = pd.read_csv(file, encoding='utf-8')
                print(f"✓ 文件 {i}: {file} - {len(df)} 条数据")
                df['Source_File'] = file  # 标记数据来源
                all_dataframes.append(df)
            except Exception as e:
                print(f"✗ 读取 {file} 失败: {e}")
        else:
            print(f"✗ 文件不存在: {file}")
    
    if not all_dataframes:
        raise ValueError("没有成功加载任何数据文件！")
    
    # 合并所有数据
    combined_df = pd.concat(all_dataframes, ignore_index=True)
    print(f"\n合并后总数据量: {len(combined_df)} 条")
    
    return combined_df

def standardize_columns(df):
    """统一列名和格式"""
    print("\n" + "=" * 60)
    print("第二步：标准化数据格式")
    print("=" * 60)
    
    # 确保关键列存在
    required_columns = ['Title', 'Content', 'Upvotes', 'Comments', 'Created Time', 'Subreddit']
    missing_cols = [col for col in required_columns if col not in df.columns]
    
    if missing_cols:
        print(f"警告：缺少以下列: {missing_cols}")
        for col in missing_cols:
            df[col] = None
    
    # 处理时间列
    if 'Created Time' in df.columns:
        try:
            # 尝试不同的时间格式
            df['Created Time'] = pd.to_datetime(df['Created Time'], unit='s', errors='coerce')
            if df['Created Time'].isna().all():
                df['Created Time'] = pd.to_datetime(df['Created Time'], errors='coerce')
        except:
            df['Created Time'] = pd.to_datetime(df['Created Time'], errors='coerce')
    
    # 统一数值类型
    df['Upvotes'] = pd.to_numeric(df['Upvotes'], errors='coerce').fillna(0).astype(int)
    df['Comments'] = pd.to_numeric(df['Comments'], errors='coerce').fillna(0).astype(int)
    
    print(f"✓ 数据格式已标准化")
    print(f"时间范围: {df['Created Time'].min()} 至 {df['Created Time'].max()}")
    
    return df

def deep_clean_data(df):
    """深度清洗数据"""
    print("\n" + "=" * 60)
    print("第三步：深度清洗")
    print("=" * 60)
    
    original_count = len(df)
    
    # 1. 清理文本
    def clean_text(text):
        if pd.isna(text):
            return ""
        text = str(text)
        text = re.sub(r'http\S+', '', text)  # 移除URL
        text = re.sub(r'\[deleted\]|\[removed\]', '', text)  # 移除被删除内容
        text = re.sub(r'\s+', ' ', text)  # 合并空格
        text = text.strip()
        return text
    
    df['Title_Clean'] = df['Title'].apply(clean_text)
    df['Content_Clean'] = df['Content'].apply(clean_text)
    df['Full_Text'] = df['Title_Clean'] + ' ' + df['Content_Clean']
    
    # 2. 去重（基于标题相似度）
    print(f"去重前: {len(df)} 条")
    df = df.drop_duplicates(subset=['Title'], keep='first')
    print(f"去重后: {len(df)} 条 (移除 {original_count - len(df)} 条)")
    
    # 3. 过滤低质量内容
    df = df[df['Title_Clean'].str.len() >= 10]  # 标题至少10字符
    df = df[df['Upvotes'] >= 0]  # 移除异常upvotes
    df = df[df['Created Time'].notna()]  # 移除无时间数据
    
    # 4. 过滤spam和bot帖子
    spam_patterns = ['[bot]', 'automod', 'moderator', 'removed by']
    df = df[~df['Title_Clean'].str.lower().str.contains('|'.join(spam_patterns), na=False)]
    
    print(f"✓ 清洗完成: 最终保留 {len(df)} 条高质量数据")
    
    return df

def extract_features(df):
    """提取分析特征"""
    print("\n" + "=" * 60)
    print("第四步：特征提取")
    print("=" * 60)
    
    # 1. 建材类型分类
    material_keywords = {
        '木材类': ['lumber', 'wood', 'timber', 'plywood', 'hardwood', 'softwood', 'mdf', 'osb'],
        '金属类': ['metal', 'steel', 'aluminum', 'aluminium', 'iron', 'copper', 'zinc'],
        '板材类': ['panel', 'board', 'sheet', 'plate', 'slab', 'drywall'],
        '型材类': ['profile', 'beam', 'channel', 'angle', 'tube', 'pipe'],
        '复合材料': ['composite', 'laminate', 'fiberglass', 'pvc', 'vinyl'],
        '石材类': ['concrete', 'cement', 'brick', 'stone', 'tile', 'marble']
    }
    
    def categorize(text):
        text_lower = text.lower()
        cats = [cat for cat, kws in material_keywords.items() 
                if any(kw in text_lower for kw in kws)]
        return ', '.join(cats) if cats else '其他'
    
    df['Material_Category'] = df['Full_Text'].apply(categorize)
    
    # 2. 商业机会信号
    df['Has_Price_Signal'] = df['Full_Text'].str.lower().str.contains(
        'price|cost|expensive|cheap|discount|sale|budget', na=False)
    
    df['Has_Supply_Issue'] = df['Full_Text'].str.lower().str.contains(
        'shortage|delay|backorder|out of stock|supply chain|lead time', na=False)
    
    df['Has_Quality_Issue'] = df['Full_Text'].str.lower().str.contains(
        'defect|quality|problem|issue|broken|damaged|warranty', na=False)
    
    df['Has_Demand_Signal'] = df['Full_Text'].str.lower().str.contains(
        'need|looking for|where to buy|recommend|best|alternative', na=False)
    
    # 3. 时间特征
    df['Year'] = df['Created Time'].dt.year
    df['Month'] = df['Created Time'].dt.month
    df['Quarter'] = df['Created Time'].dt.quarter
    df['Week'] = df['Created Time'].dt.isocalendar().week
    df['DayOfWeek'] = df['Created Time'].dt.dayofweek
    df['Hour'] = df['Created Time'].dt.hour
    
    # 4. 互动指标
    df['Engagement_Score'] = df['Upvotes'] + df['Comments'] * 2
    df['Engagement_Level'] = pd.cut(df['Engagement_Score'], 
                                     bins=[0, 10, 50, 200, float('inf')],
                                     labels=['低', '中', '高', '极高'])
    
    # 5. 文本长度特征
    df['Title_Length'] = df['Title_Clean'].str.len()
    df['Content_Length'] = df['Content_Clean'].str.len()
    df['Has_Long_Content'] = df['Content_Length'] > 200
    
    print(f"✓ 已提取 {len([c for c in df.columns if c not in ['Title', 'Content', 'URL']])} 个特征维度")
    
    return df

def generate_analysis_package(df, output_dir='analysis_package'):
    """生成AI分析数据包"""
    print("\n" + "=" * 60)
    print("第五步：生成分析数据包")
    print("=" * 60)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 完整清洗数据
    df.to_csv(f'{output_dir}/complete_cleaned_data.csv', index=False, encoding='utf-8')
    print(f"✓ 完整数据: complete_cleaned_data.csv ({len(df)} 条)")
    
    # 2. 高价值机会子集
    high_value = df[
        (df['Has_Price_Signal']) | 
        (df['Has_Supply_Issue']) |
        (df['Engagement_Score'] > df['Engagement_Score'].quantile(0.8))
    ].copy()
    high_value.to_csv(f'{output_dir}/high_value_opportunities.csv', index=False, encoding='utf-8')
    print(f"✓ 高价值机会: high_value_opportunities.csv ({len(high_value)} 条)")
    
    # 3. 按建材类型分类导出
    for category in df['Material_Category'].unique():
        if category != '其他':
            subset = df[df['Material_Category'].str.contains(category, na=False)]
            if len(subset) >= 10:
                filename = f'{output_dir}/{category.replace("/", "_")}_data.csv'
                subset.to_csv(filename, index=False, encoding='utf-8')
                print(f"✓ {category}: {filename} ({len(subset)} 条)")
    
    # 4. 生成统计摘要JSON - 修复时间处理
    valid_times = df['Created Time'].dropna()
    
    summary = {
        'data_overview': {
            'total_records': int(len(df)),
            'date_range': {
                'start': valid_times.min().strftime('%Y-%m-%d') if len(valid_times) > 0 else 'N/A',
                'end': valid_times.max().strftime('%Y-%m-%d') if len(valid_times) > 0 else 'N/A'
            },
            'sources': df['Source_File'].unique().tolist() if 'Source_File' in df.columns else [],
            'missing_timestamps': int(df['Created Time'].isna().sum())
        },
        'material_distribution': df['Material_Category'].value_counts().head(10).to_dict(),
        'subreddit_distribution': df['Subreddit'].value_counts().head(10).to_dict(),
        'opportunity_signals': {
            'price_discussions': int(df['Has_Price_Signal'].sum()),
            'supply_issues': int(df['Has_Supply_Issue'].sum()),
            'quality_issues': int(df['Quality_Issue'].sum()),
            'demand_signals': int(df['Has_Demand_Signal'].sum())
        },
        'engagement_stats': {
            'avg_upvotes': float(df['Upvotes'].mean()),
            'avg_comments': float(df['Comments'].mean()),
            'max_engagement': int(df['Engagement_Score'].max())
        },
        'temporal_patterns': {
            'monthly_distribution': df.groupby('Month').size().to_dict() if 'Month' in df.columns else {},
            'most_active_hour': int(df['Hour'].mode()[0]) if 'Hour' in df.columns and len(df['Hour'].mode()) > 0 else None
        }
    }
    
    with open(f'{output_dir}/data_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"✓ 统计摘要: data_summary.json")
    
    # 其他部分保持不变...
    
    return output_dir

def generate_ai_prompt(df, summary):
    """生成AI分析提示词"""
    
    # 提取前10个高互动话题作为样本
    top_topics = df.nlargest(10, 'Engagement_Score')[['Title_Clean', 'Material_Category', 'Upvotes', 'Comments']].to_dict('records')
    
    prompt = f"""
# 建材行业Reddit数据分析任务

## 数据概况
- 数据量: {summary['data_overview']['total_records']} 条
- 时间范围: {summary['data_overview']['date_range']['start']} 至 {summary['data_overview']['date_range']['end']}
- 数据来源: Reddit建材相关子版块

## 分析目标
请基于提供的数据进行以下维度的深度分析：

### 1. 市场趋势分析
- 识别2025年建材行业的热门讨论主题和趋势变化
- 分析不同建材类型（木材、金属、板材、型材等）的讨论热度时间序列
- 发现新兴材料或技术的讨论增长点

### 2. 商业机会识别
当前数据中包含以下机会信号：
- 价格相关讨论: {summary['opportunity_signals']['price_discussions']} 条
- 供应链问题: {summary['opportunity_signals']['supply_issues']} 条
- 质量问题: {summary['opportunity_signals']['quality_issues']} 条
- 需求信号: {summary['opportunity_signals']['demand_signals']} 条

请识别：
- 哪些建材存在供需不平衡（套利机会）
- 哪些产品有明显的价格波动或成本压力
- 哪些细分市场存在未满足的需求
- 哪些供应链环节存在痛点

### 3. 竞争格局洞察
- 分析用户对不同品牌/供应商的讨论和评价
- 识别市场上的质量问题和客户不满点
- 发现潜在的竞争机会或差异化点

### 4. 用户行为分析
- 分析高互动帖子的共性特征
- 识别用户最关心的问题类型
- 发现不同时间段的讨论模式

### 5. 地域市场差异
- 如果数据中包含地域信息，分析不同区域的市场特征
- 识别区域性的供需差异

## 热门话题样本
以下是互动度最高的10个话题：
{chr(10).join([f"{i+1}. {t['Title_Clean'][:80]}... (↑{t['Upvotes']} 💬{t['Comments']}) - {t['Material_Category']}" for i, t in enumerate(top_topics)])}

## 分析要求
1. 使用数据驱动的方法，避免主观臆断
2. 量化关键发现（如增长率、占比、相关性等）
3. 识别至少5个具体的商业机会或信息差
4. 提供可执行的建议（如进入哪个细分市场、解决哪个痛点）
5. 标注分析的置信度和数据支持强度

## 输出格式
请按以下结构输出分析报告：
1. 执行摘要（3-5个关键发现）
2. 详细分析（按上述5个维度）
3. 商业机会清单（优先级排序）
4. 风险提示
5. 行动建议

---
数据文件: complete_cleaned_data.csv
高价值子集: high_value_opportunities.csv
统计摘要: data_summary.json
"""
    
    return prompt

def generate_data_dictionary(df):
    """生成数据字典"""
    
    dict_text = """
# 数据字典

## 基础字段
- Title: 帖子标题（原始）
- Title_Clean: 清洗后的标题
- Content: 帖子正文内容
- Content_Clean: 清洗后的正文
- Full_Text: 标题+正文合并文本（用于分析）
- URL: 帖子链接
- Subreddit: 所属子版块
- Created Time: 发布时间（datetime格式）

## 互动指标
- Upvotes: 点赞数
- Comments: 评论数
- Engagement_Score: 综合互动得分（Upvotes + Comments*2）
- Engagement_Level: 互动等级（低/中/高/极高）

## 分类标签
- Material_Category: 建材类型分类（木材类/金属类/板材类/型材类/复合材料/石材类）
- Source_File: 数据来源文件（用于追溯）

## 商业信号（布尔值）
- Has_Price_Signal: 是否包含价格相关讨论
- Has_Supply_Issue: 是否提及供应链问题
- Has_Quality_Issue: 是否提及质量问题
- Has_Demand_Signal: 是否表达需求/寻找产品

## 时间特征
- Year: 年份
- Month: 月份（1-12）
- Quarter: 季度（1-4）
- Week: 周数（ISO周）
- DayOfWeek: 星期几（0=周一, 6=周日）
- Hour: 发布小时（0-23）

## 文本特征
- Title_Length: 标题字符长度
- Content_Length: 正文字符长度
- Has_Long_Content: 是否为长文（>200字符）

## 使用建议
1. 趋势分析：使用时间特征字段分组统计
2. 机会挖掘：筛选Has_*_Signal为True的记录
3. 热度分析：按Engagement_Score排序
4. 分类统计：按Material_Category分组
"""
    
    return dict_text

def create_quick_stats_report(df, output_dir):
    """生成快速统计报告"""
    
    # 处理时间
    valid_times = df['Created Time'].dropna()
    time_range = f"{valid_times.min().strftime('%Y-%m-%d')} 至 {valid_times.max().strftime('%Y-%m-%d')}" if len(valid_times) > 0 else "时间数据缺失"
    
    report = f"""
{'='*70}
建材数据合并与清洗报告
{'='*70}
生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

一、数据规模
{'='*70}
总记录数: {len(df):,} 条
时间跨度: {time_range}
涵盖子版块: {df['Subreddit'].nunique()} 个

二、建材类型分布
{'='*70}
{df['Material_Category'].value_counts().to_string()}

三、互动度统计
{'='*70}
平均点赞数: {df['Upvotes'].mean():.1f}
平均评论数: {df['Comments'].mean():.1f}
最高互动得分: {df['Engagement_Score'].max():,}

高互动帖子（>80分位）: {len(df[df['Engagement_Score'] > df['Engagement_Score'].quantile(0.8)])} 条

四、商业机会信号
{'='*70}
价格讨论: {df['Has_Price_Signal'].sum():,} 条 ({df['Has_Price_Signal'].sum()/len(df)*100:.1f}%)
供应链问题: {df['Has_Supply_Issue'].sum():,} 条 ({df['Has_Supply_Issue'].sum()/len(df)*100:.1f}%)
质量问题: {df['Quality_Issue'].sum():,} 条 ({df['Has_Quality_Issue'].sum()/len(df)*100:.1f}%)
需求信号: {df['Has_Demand_Signal'].sum():,} 条 ({df['Has_Demand_Signal'].sum()/len(df)*100:.1f}%)

五、时间分布
{'='*70}
月度发帖量:
{df.groupby('Month').size().to_string()}

六、最活跃子版块 TOP 5
{'='*70}
{df['Subreddit'].value_counts().head(5).to_string()}

七、TOP 10 热门帖子
{'='*70}
"""
    
    top_10 = df.nlargest(10, 'Engagement_Score')[['Title_Clean', 'Subreddit', 'Upvotes', 'Comments', 'Material_Category']]
    for idx, row in top_10.iterrows():
        report += f"\n• {row['Title_Clean'][:70]}...\n"
        report += f"  {row['Subreddit']} | ↑{row['Upvotes']} 💬{row['Comments']} | {row['Material_Category']}\n"
    
    report += f"\n{'='*70}\n"
    report += "数据文件已保存至 analysis_package/ 目录\n"
    report += "请查看 ai_analysis_prompt.txt 获取AI分析指引\n"
    report += "='*70}\n"
    
    with open(f'{output_dir}/quick_stats_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    
    return report

def main():
    """主函数"""
    print("\n" + "🚀" * 30)
    print("建材数据合并与AI分析包生成系统")
    print("🚀" * 30 + "\n")
    
    # 配置：列出所有需要合并的CSV文件
    csv_files = [
        'building_materials_data.csv',           # 第一次抓取
        'building_materials_expanded.csv',       # 第二次抓取（如果有）
        'building_materials_cleaned.csv',        # 或其他已有文件
    ]
    
    # 自动检测存在的文件
    existing_files = [f for f in csv_files if os.path.exists(f)]
    
    if not existing_files:
        print("❌ 错误：未找到任何CSV数据文件")
        print("请确保以下文件至少存在一个:")
        for f in csv_files:
            print(f"  - {f}")
        return
    
    print(f"找到 {len(existing_files)} 个数据文件:")
    for f in existing_files:
        print(f"  ✓ {f}")
    
    try:
        # 执行处理流程
        df = load_multiple_csvs(existing_files)
        df = standardize_columns(df)
        df = deep_clean_data(df)
        df = extract_features(df)
        output_dir = generate_analysis_package(df)
        report = create_quick_stats_report(df, output_dir)
        
        print("\n" + report)
        
        print("\n" + "✅" * 30)
        print("数据包生成完成！")
        print("✅" * 30)
        
        print(f"\n📦 分析数据包位置: {os.path.abspath(output_dir)}/")
        print("\n下一步:")
        print("1. 打开 ai_analysis_prompt.txt 查看AI分析提示词")
        print("2. 将 complete_cleaned_data.csv 和提示词一起发送给AI")
        print("3. 或使用 high_value_opportunities.csv 快速分析关键机会")
        
    except Exception as e:
        print(f"\n❌ 处理失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

    
