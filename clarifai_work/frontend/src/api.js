import axios from 'axios';
const api=axios.create({baseURL:import.meta.env.VITE_API_URL||(import.meta.env.DEV?'http://127.0.0.1:8000/api':'/api')});
api.interceptors.request.use(c=>{const t=localStorage.getItem('clarifai_token');if(t)c.headers.Authorization=`Bearer ${t}`;return c});
export default api;
