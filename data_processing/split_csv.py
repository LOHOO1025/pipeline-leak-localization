"""
Split a large CSV file into multiple smaller files.

Each output file contains up to `chunk_size` data rows plus a header row.
Useful for breaking down datasets that are too large for Excel or memory.
"""

import os
import csv


def split_csv(input_file_path, chunk_size=500000):
    """
    Split a large CSV file into multiple part files.

    Args:
        input_file_path: Path to the input CSV file.
        chunk_size:      Maximum number of data rows per output file.
                         Default: 500,000.
    """
    base_name = os.path.splitext(os.path.basename(input_file_path))[0]
    output_dir = os.path.dirname(os.path.abspath(input_file_path))

    try:
        with open(input_file_path, 'r', encoding='utf-8', newline='') as infile:
            reader = csv.reader(infile)

            try:
                header = next(reader)
            except StopIteration:
                print("Warning: CSV file is empty")
                return

            file_index = 1
            line_count = 0
            outfile = None
            writer = None

            for row in reader:
                if line_count % chunk_size == 0:
                    if outfile:
                        outfile.close()
                        print(f"Created: {output_path} "
                              f"(rows: {chunk_size})")

                    output_path = os.path.join(
                        output_dir,
                        f"{base_name}_part{file_index}.csv"
                    )
                    file_index += 1

                    outfile = open(output_path, 'w', encoding='utf-8',
                                   newline='')
                    writer = csv.writer(outfile)
                    writer.writerow(header)

                writer.writerow(row)
                line_count += 1

            if outfile:
                outfile.close()
                final_lines = line_count % chunk_size or chunk_size
                print(f"Created: {output_path} (rows: {final_lines})")
                print(f"\nSplit complete! Total files: {file_index - 1}")

    except FileNotFoundError:
        print(f"Error: File not found - {input_file_path}")
    except PermissionError:
        print(f"Error: Permission denied - {input_file_path}")
    except Exception as e:
        print(f"Error: {e}")


# ==================== Example Usage ====================
if __name__ == '__main__':
    input_csv = "path/to/large_file.csv"
    split_csv(input_csv, chunk_size=500000)
