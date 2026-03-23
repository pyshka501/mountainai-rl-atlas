import type { Config } from 'tailwindcss';

const config: Config = {
  content: ['./app/**/*.{ts,tsx}', './components/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        atlas: {
          bg: '#f2efe8',
          panel: '#fffdf8',
          ink: '#182126',
          accent: '#d95d39',
          moss: '#5f7c6f',
          blue: '#3f6fb5'
        }
      },
      boxShadow: {
        card: '0 14px 36px rgba(24, 33, 38, 0.09)'
      }
    }
  },
  plugins: []
};

export default config;
