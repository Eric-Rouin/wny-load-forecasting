const utc = (day: string) => new Date(`${day}T00:00:00Z`);

const dayFormat = (options: Intl.DateTimeFormatOptions) => {
  const f = new Intl.DateTimeFormat("en-US", { ...options, timeZone: "UTC" });
  return (day: string) => f.format(utc(day));
};

/** All take "YYYY-MM-DD". */
export const longDay = dayFormat({ weekday: "long", month: "long", day: "numeric" });
export const shortDay = dayFormat({ month: "short", day: "numeric" });

/** "2024-11" -> "November 2024" */
export const longMonth = (month: string) =>
  dayFormat({ month: "long", year: "numeric" })(`${month}-01`);

/** "2024-11" -> "Nov 2024" */
export const shortMonth = (month: string) => dayFormat({ month: "short", year: "numeric" })(`${month}-01`);

/** 17 -> "5 PM" */
export const clock = (hour: number) => `${hour % 12 || 12} ${hour < 12 ? "AM" : "PM"}`;

export const mw = (value: number) => `${value.toLocaleString("en-US")} MW`;
export const pct = (value: number) => `${value.toFixed(2)}%`;

/** "2026-12-22 09:31:03 EST" -> "December 22 at 9:31 AM EST" */
export function runTime(runAt: string): string {
  const [day = "", time = "", zone = ""] = runAt.split(" ");
  const [h = "0", m = "00"] = time.split(":");
  const [hour, half] = clock(Number(h)).split(" ");
  const date = dayFormat({ month: "long", day: "numeric" })(day);
  return `${date} at ${hour}:${m} ${half} ${zone}`;
}

/** Today's date in Buffalo as "YYYY-MM-DD", wherever the visitor is. */
export const buffaloToday = () =>
  new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York" }).format(new Date());

/** How a forecast day relates to today in Buffalo. */
export function relativeDay(day: string, today = buffaloToday()): "tomorrow" | "today" | "past" {
  if (day === today) return "today";
  return day > today ? "tomorrow" : "past";
}
