from src.shared.pagination import build_paginated_response, paginate_sequence


def test_build_paginated_response_calculates_total_pages():
    res = build_paginated_response(["a", "b"], total=25, page=2, page_size=10)
    assert res == {
        "items": ["a", "b"],
        "total": 25,
        "page": 2,
        "page_size": 10,
        "total_pages": 3,
    }


def test_build_paginated_response_empty_total_defaults_to_one_page():
    res = build_paginated_response([], total=0, page=1, page_size=20)
    assert res["total_pages"] == 1
    assert res["items"] == []


def test_paginate_sequence_slices_and_handles_out_of_range():
    data = list(range(1, 16))
    page1 = paginate_sequence(data, page=1, page_size=10)
    assert page1["items"] == list(range(1, 11))
    assert page1["total"] == 15
    assert page1["total_pages"] == 2

    page2 = paginate_sequence(data, page=2, page_size=10)
    assert page2["items"] == list(range(11, 16))

    page3 = paginate_sequence(data, page=3, page_size=10)
    assert page3["items"] == []
    assert page3["total"] == 15
