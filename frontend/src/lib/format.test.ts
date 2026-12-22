import { describe, expect, it } from "vitest";
import { cap, nss, pct, segments, signed, parseServerDate } from "./format";

describe("format helpers", () => {
  it("formats percentages and signed numbers", () => {
    expect(pct(0.1234, 1)).toBe("12.3%");
    expect(signed(0.5, 2)).toBe("+0.50");
    expect(signed(-3)).toBe("−3.0");
    expect(cap("severe_toxic")).toBe("Severe toxic");
  });

  it("computes net sentiment score", () => {
    expect(nss({ positive: 6, neutral: 2, negative: 2 })).toBe(40);
    expect(nss({})).toBe(0);
  });

  it("splits text into highlighted segments without losing characters", () => {
    const text = "love the camera, hate the battery";
    const out = segments(text, [{ start: 26, end: 33, key: "b" }, { start: 0, end: 4, key: "a" }]);
    expect(out.map((s) => s.text).join("")).toBe(text);
    expect(out.filter((s) => s.key).map((s) => s.text)).toEqual(["love", "battery"]);
  });

  it("treats zone-less server timestamps as UTC", () => {
    expect(parseServerDate("2026-12-22T14:00:15.452116").toISOString()).toBe("2026-12-22T14:00:15.452Z");
    expect(parseServerDate("2026-12-22T14:00:15+02:00").toISOString()).toBe("2026-12-22T12:00:15.000Z");
  });
});
