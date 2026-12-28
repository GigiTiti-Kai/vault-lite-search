#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub chunk_index: usize,
    pub heading: String,
    pub heading_path: String,
    pub line_start: usize,
    pub line_end: usize,
    pub text: String,
}

#[derive(Debug)]
struct Section {
    heading: String,
    heading_path: String,
    line_start: usize,
    line_end: usize,
    text: String,
}

pub fn chunk_markdown(markdown: &str, max_chars: usize) -> Vec<Chunk> {
    if markdown.is_empty() {
        return vec![Chunk {
            chunk_index: 0,
            heading: "Untitled".to_string(),
            heading_path: "Untitled".to_string(),
            line_start: 1,
            line_end: 1,
            text: String::new(),
        }];
    }

    let (body, skipped_lines) = strip_leading_frontmatter(markdown);
    let mut sections = split_sections(body, skipped_lines);

    if sections.is_empty() && !body.trim().is_empty() {
        sections.push(Section {
            heading: "Untitled".to_string(),
            heading_path: "Untitled".to_string(),
            line_start: skipped_lines + 1,
            line_end: markdown.lines().count().max(skipped_lines + 1),
            text: body.to_string(),
        });
    }

    let mut chunks = Vec::new();
    for section in sections {
        append_section_chunks(section, max_chars, &mut chunks);
    }

    for (index, chunk) in chunks.iter_mut().enumerate() {
        chunk.chunk_index = index;
    }

    chunks
}

fn split_sections(markdown: &str, line_offset: usize) -> Vec<Section> {
    let mut sections = Vec::new();
    let mut current: Option<Section> = None;
    let mut heading_stack: Vec<String> = Vec::new();
    let mut last_line_number = line_offset.saturating_add(1);

    for (line_index, line) in markdown.lines().enumerate() {
        let line_number = line_offset + line_index + 1;
        last_line_number = line_number;

        if let Some((level, heading)) = parse_atx_heading(line) {
            if let Some(mut section) = current.take() {
                section.line_end = line_number.saturating_sub(1);
                sections.push(section);
            }

            heading_stack.truncate(level.saturating_sub(1));
            heading_stack.push(heading.clone());

            current = Some(Section {
                heading,
                heading_path: heading_stack.join(" > "),
                line_start: line_number,
                line_end: line_number,
                text: line.to_string(),
            });
        } else if let Some(section) = current.as_mut() {
            section.text.push('\n');
            section.text.push_str(line);
            section.line_end = line_number;
        } else {
            current = Some(Section {
                heading: "Untitled".to_string(),
                heading_path: "Untitled".to_string(),
                line_start: line_number,
                line_end: line_number,
                text: line.to_string(),
            });
        }
    }

    if let Some(mut section) = current {
        if markdown.ends_with('\n') {
            section.text.push('\n');
        }
        section.line_end = last_line_number;
        sections.push(section);
    }

    sections
}

fn strip_leading_frontmatter(markdown: &str) -> (&str, usize) {
    let Some(rest) = markdown.strip_prefix("---\n") else {
        return (markdown, 0);
    };

    let mut consumed_lines = 1;
    let mut offset = 4;

    for line in rest.split_inclusive('\n') {
        consumed_lines += 1;
        offset += line.len();

        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed == "---" || trimmed == "..." {
            return (&markdown[offset..], consumed_lines);
        }
    }

    (markdown, 0)
}

fn parse_atx_heading(line: &str) -> Option<(usize, String)> {
    let trimmed_start = line.trim_start();
    let level = trimmed_start
        .chars()
        .take_while(|char| *char == '#')
        .count();

    if level == 0 || level > 6 {
        return None;
    }

    let rest = &trimmed_start[level..];
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }

    let heading = parse_heading_text(rest);
    if heading.is_empty() {
        return None;
    }

    Some((level, heading))
}

fn parse_heading_text(raw_heading: &str) -> String {
    let trimmed = raw_heading.trim();
    let Some(without_hashes) = trimmed.strip_suffix('#') else {
        return trimmed.to_string();
    };

    let closing_start = without_hashes
        .char_indices()
        .rfind(|(_, character)| *character != '#')
        .map_or(0, |(index, character)| index + character.len_utf8());
    let before_closing = &trimmed[..closing_start];

    if before_closing.ends_with(char::is_whitespace) {
        before_closing.trim_end().to_string()
    } else {
        trimmed.to_string()
    }
}

fn append_section_chunks(section: Section, max_chars: usize, chunks: &mut Vec<Chunk>) {
    let limit = max_chars.max(1);

    if section.text.chars().count() <= limit {
        chunks.push(Chunk {
            chunk_index: 0,
            heading: section.heading,
            heading_path: section.heading_path,
            line_start: section.line_start,
            line_end: section.line_end,
            text: section.text,
        });
        return;
    }

    let mut part_start_line = section.line_start;
    let mut part_end_line = section.line_start;
    let mut part_text = String::new();

    for (line_offset, line) in section.text.lines().enumerate() {
        let line_number = section.line_start + line_offset;
        let separator_len = usize::from(!part_text.is_empty());
        let line_len = line.chars().count();
        let prospective_len = part_text.chars().count() + separator_len + line_len;

        if !part_text.is_empty() && prospective_len > limit {
            chunks.push(Chunk {
                chunk_index: 0,
                heading: section.heading.clone(),
                heading_path: section.heading_path.clone(),
                line_start: part_start_line,
                line_end: part_end_line,
                text: part_text,
            });
            part_start_line = line_number;
            part_text = String::new();
        }

        if line_len > limit {
            for segment in split_long_line(line, limit) {
                chunks.push(Chunk {
                    chunk_index: 0,
                    heading: section.heading.clone(),
                    heading_path: section.heading_path.clone(),
                    line_start: line_number,
                    line_end: line_number,
                    text: segment,
                });
            }
            part_start_line = line_number + 1;
            part_end_line = line_number;
            continue;
        }

        if !part_text.is_empty() {
            part_text.push('\n');
        }
        part_text.push_str(line);
        part_end_line = line_number;
    }

    if !part_text.is_empty() {
        chunks.push(Chunk {
            chunk_index: 0,
            heading: section.heading,
            heading_path: section.heading_path,
            line_start: part_start_line,
            line_end: part_end_line,
            text: part_text,
        });
    }
}

fn split_long_line(line: &str, limit: usize) -> Vec<String> {
    let mut segments = Vec::new();
    let mut segment = String::new();

    for character in line.chars() {
        if segment.chars().count() == limit {
            segments.push(segment);
            segment = String::new();
        }
        segment.push(character);
    }

    if !segment.is_empty() {
        segments.push(segment);
    }

    segments
}
