FROM node:22-alpine AS dev
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
EXPOSE 5173
CMD ["npm", "run", "dev"]

FROM dev AS build
RUN npm run build

# static files only; caddy (deploy/) serves them in production
FROM caddy:2-alpine AS prod
COPY --from=build /app/dist /srv
