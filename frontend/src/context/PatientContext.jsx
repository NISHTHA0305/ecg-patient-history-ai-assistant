
import { createContext, useContext, useMemo, useState } from 'react'

const PatientContext = createContext(null)

export function PatientProvider({ children }) {
  const [selectedPatient, setSelectedPatient] = useState(null)
  const [chatSession, setChatSession] = useState(null)
  const [messages, setMessages] = useState([])

  const value = useMemo(
    () => ({
      selectedPatient,
      setSelectedPatient,
      chatSession,
      setChatSession,
      messages,
      setMessages
    }),
    [selectedPatient, chatSession, messages]
  )

  return (
    <PatientContext.Provider value={value}>
      {children}
    </PatientContext.Provider>
  )
}

export const usePatient = () => {
  const value = useContext(PatientContext)

  if (!value) {
    throw new Error('usePatient must be used inside PatientProvider')
  }

  return value
}
