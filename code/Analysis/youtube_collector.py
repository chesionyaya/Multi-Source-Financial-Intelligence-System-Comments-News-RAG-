# ============================================================
# youtube_collector.py — YouTube 评论数据收集脚本
# 使用 YouTube Data API v3
# ============================================================

import os
import time
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from langdetect import detect, LangDetectException

import config
from utils import setup_logger, clean_text, save_to_csv, ensure_dir, is_within_date_range

logger = setup_logger("YouTubeCollector")


class YouTubeCollector:
    """YouTube 视频 & 评论收集器"""

    def __init__(self, company_key: str = "apple"):
        self.company_key = company_key
        self.company_cfg = config.get_company_config(company_key)
        self.data_dir = config.get_company_data_dir(company_key)
        self.youtube = build("youtube", "v3", developerKey=config.YOUTUBE_API_KEY)
        ensure_dir(self.data_dir)
        logger.info(f"YouTube API client initialized for: {self.company_cfg['name']}")

    # --------------------------------------------------
    # 1. 搜索视频
    # --------------------------------------------------
    def search_videos(self, query: str, max_results: int = 20) -> list[dict]:
        """
        根据关键词搜索 YouTube 视频，仅保留时间范围内的结果。
        """
        logger.info(f"Searching videos for: '{query}' (max {max_results})")
        videos = []
        next_page_token = None

        while len(videos) < max_results:
            try:
                request = self.youtube.search().list(
                    q=query,
                    part="snippet",
                    type="video",
                    order="relevance",
                    publishedAfter=f"{config.DATE_START}T00:00:00Z",
                    publishedBefore=f"{config.DATE_END}T23:59:59Z",
                    maxResults=min(50, max_results - len(videos)),
                    pageToken=next_page_token,
                )
                response = request.execute()
            except HttpError as e:
                logger.error(f"YouTube search API error: {e}")
                break

            for item in response.get("items", []):
                snippet = item["snippet"]
                videos.append({
                    "video_id": item["id"]["videoId"],
                    "title": snippet["title"],
                    "channel_name": snippet["channelTitle"],
                    "published_at": snippet["publishedAt"],
                    "description": snippet.get("description", ""),
                })

            next_page_token = response.get("nextPageToken")
            if not next_page_token:
                break
            time.sleep(0.2)  # 避免请求过快

        logger.info(f"  → Found {len(videos)} videos for '{query}'")
        return videos

    # --------------------------------------------------
    # 2. 获取视频详细信息（观看数、点赞数等）
    # --------------------------------------------------
    def get_video_details(self, video_ids: list[str]) -> dict:
        """
        批量获取视频的统计数据。
        返回: {video_id: {view_count, like_count, comment_count}}
        """
        details = {}
        # API 每次最多查 50 个视频
        for i in range(0, len(video_ids), 50):
            batch = video_ids[i : i + 50]
            try:
                request = self.youtube.videos().list(
                    part="statistics",
                    id=",".join(batch),
                )
                response = request.execute()
            except HttpError as e:
                logger.error(f"YouTube videos.list API error: {e}")
                continue

            for item in response.get("items", []):
                stats = item.get("statistics", {})
                details[item["id"]] = {
                    "view_count": int(stats.get("viewCount", 0)),
                    "like_count": int(stats.get("likeCount", 0)),
                    "comment_count": int(stats.get("commentCount", 0)),
                }
            time.sleep(0.2)

        return details

    # --------------------------------------------------
    # 3. 获取视频评论
    # --------------------------------------------------
    def get_comments(self, video_id: str, max_comments: int = 500) -> list[dict]:
        """
        获取指定视频的评论（顶层评论），自动过滤非英语评论。
        """
        comments = []
        filtered_count = 0
        next_page_token = None

        while len(comments) < max_comments:
            try:
                request = self.youtube.commentThreads().list(
                    part="snippet",
                    videoId=video_id,
                    maxResults=min(100, max_comments - len(comments)),
                    order="relevance",
                    textFormat="plainText",
                    pageToken=next_page_token,
                )
                response = request.execute()
            except HttpError as e:
                # 评论可能被关闭
                if e.resp.status == 403:
                    logger.warning(f"  Comments disabled for video {video_id}")
                else:
                    logger.error(f"  Comment API error for {video_id}: {e}")
                break

            for item in response.get("items", []):
                snippet = item["snippet"]["topLevelComment"]["snippet"]
                text = clean_text(snippet["textDisplay"])

                # 过滤非英语评论
                if not self._is_english(text):
                    filtered_count += 1
                    continue

                comments.append({
                    "comment_text": text,
                    "comment_likes": snippet.get("likeCount", 0),
                    "comment_date": snippet["publishedAt"],
                    "author": snippet.get("authorDisplayName", ""),
                })

            next_page_token = response.get("nextPageToken")
            if not next_page_token:
                break
            time.sleep(0.2)

        if filtered_count > 0:
            logger.info(f"    (filtered {filtered_count} non-English comments)")

        return comments

    @staticmethod
    def _is_english(text: str) -> bool:
        """检测文本是否为英语"""
        if not text or len(text.strip()) < 5:
            return True  # 太短的文本无法可靠检测，默认保留
        try:
            return detect(text) == "en"
        except LangDetectException:
            return True  # 检测失败时默认保留

    # --------------------------------------------------
    # 4. 主流程：收集所有数据
    # --------------------------------------------------
    def collect_all(self) -> None:
        """执行完整的数据收集流程"""
        all_data = []
        seen_video_ids = set()  # 去重

        for query in self.company_cfg["search_queries"]:
            logger.info(f"\n{'='*60}")
            logger.info(f"Processing query: '{query}'")
            logger.info(f"{'='*60}")

            # 搜索视频
            videos = self.search_videos(query, config.YOUTUBE_MAX_VIDEOS_PER_QUERY)

            # 过滤已处理的视频
            new_videos = [v for v in videos if v["video_id"] not in seen_video_ids]
            for v in new_videos:
                seen_video_ids.add(v["video_id"])

            if not new_videos:
                logger.info("  → All videos already processed, skipping.")
                continue

            # 获取视频统计数据
            video_ids = [v["video_id"] for v in new_videos]
            details = self.get_video_details(video_ids)

            # 获取每个视频的评论
            for video in new_videos:
                vid = video["video_id"]
                stats = details.get(vid, {})

                logger.info(f"  Fetching comments for: {video['title'][:50]}...")
                comments = self.get_comments(vid, config.YOUTUBE_MAX_COMMENTS_PER_VIDEO)
                logger.info(f"    → Got {len(comments)} comments")

                for comment in comments:
                    all_data.append({
                        "video_id": vid,
                        "video_title": video["title"],
                        "channel_name": video["channel_name"],
                        "video_published_at": video["published_at"],
                        "view_count": stats.get("view_count", 0),
                        "like_count": stats.get("like_count", 0),
                        "comment_text": comment["comment_text"],
                        "comment_likes": comment["comment_likes"],
                        "comment_date": comment["comment_date"],
                        "comment_author": comment["author"],
                        "search_query": query,
                    })

                time.sleep(0.5)  # 评论抓取间隔

        # 保存结果
        if all_data:
            output_path = os.path.join(self.data_dir, "youtube_comments.csv")
            save_to_csv(all_data, output_path)
            logger.info(f"\n✅ YouTube collection complete! {self.company_cfg['name']}: {len(all_data)} rows")
        else:
            logger.warning("No YouTube data collected.")


# --------------------------------------------------
# 入口
# --------------------------------------------------
if __name__ == "__main__":
    company = config.parse_company_arg("YouTube comment collector")
    collector = YouTubeCollector(company)
    collector.collect_all()
