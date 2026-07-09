from main import get_open_alerts, get_open_work_orders, get_resource_status


def main() -> None:
    alerts = get_open_alerts()
    assert alerts["data_source"] == "postgresql"
    assert alerts["count"] >= 7

    mix_002 = get_resource_status("MIX-002")
    assert mix_002["data_source"] == "postgresql"
    assert mix_002["count"] == 1
    assert mix_002["resources"][0]["status"] == "MAINTENANCE"
    assert mix_002["resources"][0]["health_score"] == 58

    all_resources = get_resource_status()
    assert all_resources["data_source"] == "postgresql"
    assert all_resources["count"] == 15

    work_orders = get_open_work_orders()
    assert work_orders["data_source"] == "postgresql"
    assert work_orders["count"] >= 7

    print("Direct PostgreSQL tool checks passed.")


if __name__ == "__main__":
    main()
