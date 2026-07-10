try:
    from ddgs import DDGS
except ImportError:  # tên gói cũ, giữ để tương thích
    from duckduckgo_search import DDGS

SEARCH_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_google",
        "description": (
            "Tìm kiếm thông tin trên Internet. Dùng khi câu hỏi cần dữ liệu mới, "
            "thời sự, giá cả, sự kiện gần đây, hoặc thông tin ngoài kiến thức đã huấn luyện."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Từ khóa tìm kiếm"}
            },
            "required": ["query"],
        },
    },
}


def search_web(query: str, max_results: int = 5) -> str:
    with DDGS() as ddgs:
        results = list(ddgs.text(query, region="vn-vi", max_results=max_results))
    if not results:
        return "Không tìm thấy kết quả nào."
    return "\n".join(f"- {r['title']}: {r['body']} ({r['href']})" for r in results)
