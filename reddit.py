import praw
import pandas as pd
import time

# 配置 Reddit API
reddit = praw.Reddit(client_id='b9CF-n9JYOEfF3jwd3MBsA',
                     client_secret='TRiXyCJJSbpJbMM_4nz12RzWON16uA',
                     user_agent='zhefuApp:v1.0 (by /u/Ok_Combination_474)')


# 扩展子版块列表
subreddits = ['Construction', 'BuildingMaterials', 'DIY', 'Architecture', 'HomeImprovement', 'Woodworking', 'RealEstate', 'TinyHouses', 'HomemadeTools']
all_posts = []

# 时间范围：放宽到2024-01-01（如果2025太少）
start_time = int(time.mktime(time.strptime("2024-01-01", "%Y-%m-%d")))
end_time = int(time.time())

total_posts_to_fetch = 5000  # 先目标5000，测试跑
posts_fetched = 0
batch_size = 50  # 减小批次，避免API限流

time.sleep(1)

for subreddit_name in subreddits:
    print(f"🚀 开始抓取 r/{subreddit_name}")
    subreddit = reddit.subreddit(subreddit_name)
    
    # 试试hot和新排序，交替跑
    sorts = ['hot', 'new']  # 或加 'top'
    for sort in sorts:
        try:
            for post in subreddit.hot(limit=500):  # 每个排序限500，避免超时
                if post.created_utc < start_time or post.created_utc > end_time:
                    continue
                
                # 关键词过滤：只抓含建材关键词的帖子，提高质量
                if any(word in post.title.lower() or word in post.selftext.lower() 
                       for word in ['profile', 'panel', 'board', 'material', 'lumber', 'sheet', 'plywood']):
                    post_data = {
                        'Title': post.title,
                        'URL': post.url,
                        'Content': post.selftext,
                        'Upvotes': post.score,
                        'Comments': post.num_comments,
                        'Created Time': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(post.created_utc)),
                        'Subreddit': subreddit_name,
                        'Sort_Type': sort  # 新增：记录排序类型
                    }
                    
                    # 抓评论（限前10条，避免太慢）
                    comments = [comment.body for comment in list(post.comments.list())[:10]]
                    post_data['Comments Detail'] = '; '.join(comments)  # 合并成字符串，节省空间
                    
                    all_posts.append(post_data)
                    posts_fetched += 1
                    print(f"📈 已抓 {posts_fetched} 条 | 当前子版: {subreddit_name}")
                
                if posts_fetched >= total_posts_to_fetch:
                    break
            
            if posts_fetched >= total_posts_to_fetch:
                break
                
        except Exception as e:
            print(f"❌ {sort} 排序出错: {e}")
            time.sleep(2)  # 出错多等会儿
    
    if posts_fetched >= total_posts_to_fetch:
        break

# 保存
df = pd.DataFrame(all_posts)
df.to_csv('building_materials_expanded.csv', index=False, encoding='utf-8')
print(f"🎉 抓取结束！总计 {len(df)} 条，保存到 building_materials_expanded.csv")
print(df.head())  # 预览

