package cashfree.risk;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

final class CsvUtil {
	private CsvUtil() {
	}

	static String[] parse(String line) {
		ArrayList<String> out = new ArrayList<>();
		StringBuilder cell = new StringBuilder();
		boolean quoted = false;
		for (int i = 0; i < line.length(); i++) {
			char c = line.charAt(i);
			if (c == '"') {
				if (quoted && i + 1 < line.length() && line.charAt(i + 1) == '"') {
					cell.append('"');
					i++;
				} else
					quoted = !quoted;
			} else if (c == ',' && !quoted) {
				out.add(cell.toString());
				cell.setLength(0);
			} else
				cell.append(c);
		}
		out.add(cell.toString());
		return out.toArray(String[]::new);
	}

	static void writeRow(Writer writer, Object... values) throws IOException {
		for (int i = 0; i < values.length; i++) {
			if (i > 0)
				writer.write(',');
			String s = Objects.toString(values[i], "");
			if (s.indexOf(',') >= 0 || s.indexOf('"') >= 0 || s.indexOf('\n') >= 0) {
				writer.write('"');
				writer.write(s.replace("\"", "\"\""));
				writer.write('"');
			} else
				writer.write(s);
		}
		writer.write("\r\n");
	}

	static BufferedReader reader(Path path) throws IOException {
		return Files.newBufferedReader(path, StandardCharsets.UTF_8);
	}
}
