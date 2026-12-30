import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  devIndicators: false, // hides the small Next.js button while developing
  // Lets Next.js read our Tailwind styles
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
