/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#FFF8F0",
        blueprint: "#FFF5EB",
        panel: "#FFF0E5",
        card: "#FFFFFF",
        border: "#E8D5C4",
        line: "#DCC7B0",
        accent: {
          DEFAULT: "#ea7e30", // Warm Orange
          light: "#f5a050",
          dark: "#c46520",
        },
      },
      boxShadow: {
        glow: "0 0 12px 2px rgba(234, 126, 48, 0.12), 0 0 4px 1px rgba(234, 126, 48, 0.08)",
        card: "0 4px 12px -2px rgba(180, 140, 100, 0.10), 0 2px 6px -1px rgba(180, 140, 100, 0.06)",
        inset: "inset 0 1px 2px rgba(180, 140, 100, 0.06)",
      },
    },
  },
  plugins: [],
};
