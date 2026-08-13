import praw
import pandas as pd
import time

reddit = praw.Reddit(client_id='b9CF-n9JYOEfF3jwd3MBsA',
                     client_secret='TRiXyCJJSbpJbMM_4nz12RzWON16uA',
                     user_agent='zhefuApp:v1.0 (by /u/Ok_Combination_474)')


subreddits = ['Construction', 'BuildingMaterials', 'DIY', 'Architecture', 'HomeImprovement', 'Woodworking', 'RealEstate', 'TinyHouses', 'HomemadeTools']
all_posts = []

start_time = int(time.mktime(time.strptime("2024-01-01", "%Y-%m-%d")))
end_time = int(time.time())

total_posts_to_fetch = 10000 
posts_fetched = 0
batch_size = 50  

time.sleep(1)

for subreddit_name in subreddits:
    print(f"🚀 开始抓取 r/{subreddit_name}")
    subreddit = reddit.subreddit(subreddit_name)
    
    sorts = ['hot', 'new'] 
    for sort in sorts:
        try:
            for post in subreddit.hot(limit=500):  
                if post.created_utc < start_time or post.created_utc > end_time:
                    continue
                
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
                        'Sort_Type': sort  
                    }
                    
                    comments = [comment.body for comment in list(post.comments.list())[:10]]
                    post_data['Comments Detail'] = '; '.join(comments)  
                    
                    all_posts.append(post_data)
                    posts_fetched += 1
                    print(f"📈 已抓 {posts_fetched} 条 | 当前子版: {subreddit_name}")
                
                if posts_fetched >= total_posts_to_fetch:
                    break
            
            if posts_fetched >= total_posts_to_fetch:
                break
                
        except Exception as e:
            print(f"❌ {sort} 排序出错: {e}")
            time.sleep(2)  
    
    if posts_fetched >= total_posts_to_fetch:
        break

df = pd.DataFrame(all_posts)
df.to_csv('building_materials_expanded.csv', index=False, encoding='utf-8')
print(f"🎉 抓取结束！总计 {len(df)} 条，保存到 building_materials_expanded.csv")
print(df.head()) 

