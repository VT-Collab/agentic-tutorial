# Dev server only; the site itself is static (npm run build -> dist/, published to GitHub Pages).
FROM node:22-alpine
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
EXPOSE 5173
CMD ["npm", "run", "dev"]
