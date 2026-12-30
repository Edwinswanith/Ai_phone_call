import { Link, Navigate, Route, Routes } from 'react-router'

import { AppShell } from './layout/AppShell'
import { AuthGate } from './layout/AuthGate'
import { ActivityPage } from './pages/ActivityPage'
import { AppointmentsPage } from './pages/AppointmentsPage'
import { CalendarPage } from './pages/CalendarPage'
import { CallsPage } from './pages/CallsPage'
import { DoctorPage } from './pages/DoctorPage'
import { DoctorsPage } from './pages/DoctorsPage'
import { PatientPage } from './pages/PatientPage'
import { PatientsPage } from './pages/PatientsPage'
import { SettingsPage } from './pages/SettingsPage'
import { EmptyState } from './components/States'

export function HospitalApp() {
  return <AuthGate>
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<AppointmentsPage />} />
        <Route path="overview" element={<Navigate to="/" replace />} />
        <Route path="appointments" element={<Navigate to="/" replace />} />
        <Route path="calendar" element={<CalendarPage />} />
        <Route path="doctors" element={<DoctorsPage />} />
        <Route path="doctors/:doctorId" element={<DoctorPage />} />
        <Route path="patients" element={<PatientsPage />} />
        <Route path="patients/:patientId" element={<PatientPage />} />
        <Route path="calls" element={<CallsPage />} />
        <Route path="activity" element={<ActivityPage />} />
        <Route path="settings" element={<SettingsPage />} />
        <Route path="*" element={<EmptyState title="Page not found">
          <Link className="text-primary underline" to="/">Go to appointments</Link>
        </EmptyState>} />
      </Route>
    </Routes>
  </AuthGate>
}
