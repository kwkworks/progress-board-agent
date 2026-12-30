"""읽은 책을 기록하고 월별로 세는 봇"""
import csv


def record(title, month, path="books.csv"):
    with open(path, "a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow([title, month])


def count(month, path="books.csv"):
    with open(path, encoding="utf-8") as f:
        return sum(1 for row in csv.reader(f) if row[1] == month)
