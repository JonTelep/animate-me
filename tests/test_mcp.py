from animate_me.mcp_server import handle


def test_initialize_and_list_tools():
    init = handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        }
    )
    assert init["result"]["serverInfo"]["name"] == "animate-me"
    assert init["result"]["protocolVersion"] == "2024-11-05"
    listed = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [tool["name"] for tool in listed["result"]["tools"]]
    assert names == ["animate_video"]


def test_notifications_have_no_response():
    assert handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_missing_video_is_a_tool_error(tmp_path):
    response = handle(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "animate_video",
                "arguments": {"video_path": str(tmp_path / "nope.mp4")},
            },
        }
    )
    assert response["result"]["isError"] is True
    assert "not found" in response["result"]["content"][0]["text"].lower()
