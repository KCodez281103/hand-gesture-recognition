from collections import Counter


def class_distribution_table(rows: list[dict[str, str]]) -> str:
    classes = sorted({row["class_name"] for row in rows})
    counters = {
        split: Counter(row["class_name"] for row in rows if row["split"] == split)
        for split in ("train", "val", "test")
    }

    header = f"{'class':<24} {'train':>8} {'val':>8} {'test':>8} {'total':>8}"
    output = [header, "-" * len(header)]

    for class_name in classes:
        train_count = counters["train"][class_name]
        val_count = counters["val"][class_name]
        test_count = counters["test"][class_name]
        total_count = train_count + val_count + test_count
        output.append(
            f"{class_name:<24} {train_count:>8} {val_count:>8} "
            f"{test_count:>8} {total_count:>8}"
        )

    output.append("-" * len(header))
    output.append(
        f"{'TOTAL':<24} {sum(counters['train'].values()):>8} "
        f"{sum(counters['val'].values()):>8} {sum(counters['test'].values()):>8} "
        f"{len(rows):>8}"
    )
    return "\n".join(output)
