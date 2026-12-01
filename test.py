import os
import shutil
from pathlib import Path


def delete_folders_not_in_other_dir(source_dir, reference_dir, dry_run=True):
    """
    Удаляет папки из source_dir, которых нет в reference_dir.

    Args:
        source_dir: директория, из которой удаляем папки
        reference_dir: директория-эталон, с которой сравниваем
        dry_run: если True, только показывает что будет удалено, не удаляет
    """
    source = Path(source_dir)
    reference = Path(reference_dir)

    if not source.is_dir():
        print(f"Ошибка: '{source_dir}' не является директорией")
        return
    if not reference.is_dir():
        print(f"Ошибка: '{reference_dir}' не является директорией")
        return

    # Получаем названия папок в reference_dir
    reference_folders = {item.name for item in reference.iterdir() if item.is_dir()}

    deleted_count = 0
    for item in source.iterdir():
        if item.is_dir() and item.name not in reference_folders:
            if dry_run:
                print(f"[DRY RUN] Будет удалено: {item}")
            else:
                try:
                    shutil.rmtree(item)
                    print(f"Удалено: {item}")
                    deleted_count += 1
                except Exception as e:
                    print(f"Ошибка при удалении {item}: {e}")

    if dry_run:
        print("\nЭто был предпросмотр. Установите dry_run=False для реального удаления.")
    else:
        print(f"\nВсего удалено папок: {deleted_count}")


if __name__ == "__main__":
    # Укажите свои пути
    SOURCE_DIR = r"C:\Prog\drone_drl\drone_learning\train\tb_logs"
    REFERENCE_DIR = r"C:\Prog\drone_drl\drone_learning\train\models"

    # Сначала предпросмотр (безопасно)
    delete_folders_not_in_other_dir(SOURCE_DIR, REFERENCE_DIR, dry_run=False)

    # Раскомментируйте, когда убедитесь, что всё правильно:
    # delete_folders_not_in_other_dir(SOURCE_DIR, REFERENCE_DIR, dry_run=False)