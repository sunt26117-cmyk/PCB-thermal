const SEPARATOR = /[,;\t]/;
const TIME_HEADER = /^(?:elapsedtime|elapsedt|time|时间|t)(.*)$/i;
const TEMP_HEADER = /^(?:(?:measured)?(?:temperature|temp)|(?:实测)?温度|t)(.*)$/i;
const SECONDS = /^(?:s|sec|seconds?|秒)?$/i;
const MILLISECONDS = /^(?:ms|msec|milliseconds?|毫秒)$/i;
const CELSIUS = /^(?:c|℃|celsius|摄氏度)?$/i;
const FAHRENHEIT = /^(?:f|℉|fahrenheit|华氏度)$/i;
const DECIMAL_TIME_WITH_SEMICOLON = /^ *[+-]?(?:\d+,\d*|,\d+)(?:e[+-]?\d+)? *;/i;

function fieldPattern(separators) {
  return new RegExp('^(?:[^\\S\\t]*"((?:[^"]|"")*)"[^\\S\\t]*|([^"' +
    separators + ']*))(?=$|[' + separators + '])');
}

const MIXED_FIELD = fieldPattern(',;\\t');
const FIXED_FIELDS = {
  ',': fieldPattern(','),
  ';': fieldPattern(';'),
  '\t': fieldPattern('\\t'),
};

function fieldValue(match) {
  if (!match) return null;
  return (match[1]?.replaceAll('""', '"') ?? match[2]).trim();
}

function firstTwoFields(line, separator) {
  if (separator === '' || (separator === undefined && !SEPARATOR.test(line) && !line.includes('"'))) {
    return line.trim().split(/\s+/, 2);
  }

  const pattern = FIXED_FIELDS[separator] ?? MIXED_FIELD;
  const first = line.match(pattern);
  if (!first) return [null];
  if (first[0].length === line.length) return [fieldValue(first)];
  const second = line.slice(first[0].length + 1).match(pattern);
  return [fieldValue(first), fieldValue(second)];
}

function firstSeparator(line) {
  const first = line.match(MIXED_FIELD);
  return first ? (line[first[0].length] ?? '') : '';
}

function headerUnit(field, header) {
  const name = (field ?? '').replace(/[\s_().\[\]/°（）［］-]/g, '');
  return name.match(header)?.[1];
}

function numberValue(field, separator) {
  if (!field) return NaN;
  return Number(separator === ';' ? field.replace(',', '.') : field);
}

function fieldProblem(field, value, label) {
  if (field === undefined || field === '') return `缺少${label}`;
  if (!Number.isFinite(value)) return `${label}无效`;
  return '';
}

function headerlessFields(line, separator) {
  const decimalTime = DECIMAL_TIME_WITH_SEMICOLON.test(line);
  if (separator === ';' || decimalTime) {
    const fields = firstTwoFields(line, ';');
    if (decimalTime || fields.every((field) => Number.isFinite(numberValue(field, ';')))) {
      return { fields, separator: ';' };
    }
  }
  return { fields: firstTwoFields(line), separator: '' };
}

function rowProblems(fields, values) {
  return [
    fieldProblem(fields[0], values[0], '时间'),
    fieldProblem(fields[1], values[1], '温度'),
  ].filter(Boolean);
}

export function parseMeasuredCsv(text) {
  const lines = text.replace(/^\uFEFF/, '').split(/\r\n|\n|\r/);
  const points = [];
  const skipped = [];
  let firstRow = true;
  let fileSeparator;
  let milliseconds = false;
  let fahrenheit = false;

  for (const [index, line] of lines.entries()) {
    if (!line.trim() && !line.includes('\t')) continue;

    const separator = firstSeparator(line);
    if (firstRow) {
      firstRow = false;
      const [time, temperature] = firstTwoFields(line, separator);
      const timeUnit = headerUnit(time, TIME_HEADER);
      const tempUnit = headerUnit(temperature, TEMP_HEADER);
      if (timeUnit !== undefined && tempUnit !== undefined) {
        fileSeparator = separator;
        milliseconds = MILLISECONDS.test(timeUnit);
        fahrenheit = FAHRENHEIT.test(tempUnit);
        const problems = [];
        if (!milliseconds && !SECONDS.test(timeUnit)) problems.push(`不支持的时间单位：${timeUnit}`);
        if (!fahrenheit && !CELSIUS.test(tempUnit)) problems.push(`不支持的温度单位：${tempUnit}`);
        if (problems.length) {
          return { points, skipped: [{ line: index + 1, reason: problems.join('、') }] };
        }
        continue;
      }
    }

    const row = fileSeparator === undefined
      ? headerlessFields(line, separator)
      : { fields: firstTwoFields(line, fileSeparator), separator: fileSeparator };
    const values = row.fields.map((field) => numberValue(field, row.separator));
    const problems = rowProblems(row.fields, values);
    if (problems.length) {
      let reason = problems.join('、');
      if (fileSeparator !== undefined && separator && separator !== fileSeparator && row.fields.length < 2) {
        // Diagnose legacy mixed rows without importing values from another column layout.
        const mixedFields = firstTwoFields(line);
        if (mixedFields.length === 2) {
          const mixedProblems = rowProblems(mixedFields, mixedFields.map((field) => numberValue(field)));
          reason = mixedProblems.join('、') || '分隔符与表头不一致';
        }
      }
      skipped.push({ line: index + 1, reason });
    } else {
      const [time, temperature] = values;
      points.push({
        t: milliseconds ? time / 1000 : time,
        tempC: fahrenheit ? (temperature - 32) * (5 / 9) : temperature,
      });
    }
  }

  return { points, skipped };
}
