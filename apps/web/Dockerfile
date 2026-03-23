FROM node:20-alpine

WORKDIR /app
COPY apps/web/package.json ./package.json
COPY apps/web/tsconfig.json ./tsconfig.json
COPY apps/web/next-env.d.ts ./next-env.d.ts
COPY apps/web/next.config.mjs ./next.config.mjs
COPY apps/web/postcss.config.mjs ./postcss.config.mjs
COPY apps/web/tailwind.config.ts ./tailwind.config.ts
COPY apps/web/app ./app
COPY apps/web/components ./components
COPY apps/web/lib ./lib

RUN npm install
RUN npm run build

ENV NODE_ENV=production
EXPOSE 3000
CMD ["npm", "run", "start"]
